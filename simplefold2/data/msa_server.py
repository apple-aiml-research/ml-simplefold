#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Optional MSA search through the public ColabFold MMseqs2 server (opt-in).

This sends the protein sequences to a third-party service (https://api.colabfold.com by
default, operated by the ColabFold/MMseqs2 team; see their terms of use and keep the request
rate low). The search runs against UniRef30 and the ColabFold environmental databases, and one
A3M per unique sequence is written to ``out_dir`` and reused on later runs.

The protocol (submit a ticket, poll it, download a tar.gz with ``uniref.a3m`` and
``bfd.mgnify30.metaeuk30.smag30.a3m``) is the one used by ColabFold's own client. Timeouts,
connection errors and truncated or corrupt downloads are retried, as in that client, and so are
HTTP 429 and 5xx answers, until the search's timeout.
"""

import hashlib
import io
import logging
import tarfile
import time
import zlib
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_HOST = "https://api.colabfold.com"
RESULT_FILES = ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m")
TRANSIENT_HTTP = (429, 500, 502, 503, 504)


def _sequence_key(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()[:16]


def _split_blocks(text: str) -> dict:
    """Server A3M files hold one block per query, separated by NUL bytes, each starting with the
    query header ``>{101 + index}``."""
    blocks = {}
    for block in text.split("\x00"):
        block = block.strip("\n")
        if not block.startswith(">"):
            continue
        header = block.splitlines()[0][1:].split()[0]
        if header.isdigit():
            blocks[int(header)] = blocks.get(int(header), "") + block + "\n"
    return blocks


def _merge_blocks(primary: str, extra: str) -> str:
    """Append the hits of ``extra`` to ``primary``, dropping its duplicate query record."""
    if not extra:
        return primary
    lines = extra.splitlines()
    # skip the query header and sequence of the second database
    i = 1
    while i < len(lines) and not lines[i].startswith(">"):
        i += 1
    return primary.rstrip("\n") + "\n" + "\n".join(lines[i:]) + "\n"


def _with_retries(request, deadline: float, what: str, parse=None):
    """``request()``, retried on timeouts, connection errors, truncated or corrupt downloads and
    HTTP 429/5xx with a backoff of 5 s doubling to 60 s, until ``deadline`` (a ``time.time()``
    value). ``parse`` (optional) turns a response into a value; a truncated or corrupt download
    raises while parsing it, which is retried as well."""
    import requests

    delay = 5.0
    while True:
        try:
            r = request()
            r.raise_for_status()
            return r if parse is None else parse(r)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError, requests.exceptions.ContentDecodingError) as e:
            problem = type(e).__name__
        except (tarfile.TarError, EOFError, zlib.error, UnicodeDecodeError) as e:
            problem = f"incomplete or corrupt download ({e})"
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code not in TRANSIENT_HTTP:
                raise
            problem = f"HTTP {code}"
        if time.time() + delay > deadline:
            raise TimeoutError(f"The ColabFold MSA server did not answer the {what} in time ({problem})")
        log.warning(f"ColabFold MSA server {what} failed ({problem}); retrying in {delay:.0f} s")
        time.sleep(delay)
        delay = min(2 * delay, 60.0)


def _result_texts(response) -> dict:
    """The A3M files of a result tar.gz, by file name. A truncated or corrupt archive raises here,
    so that ``_with_retries`` retries the download."""
    texts = {}
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in RESULT_FILES:
                texts[name] = tar.extractfile(member).read().decode()
    return texts


def search(sequences: list[str], host: str = DEFAULT_HOST, use_env: bool = True, poll_s: float = 10.0,
           timeout_s: float = 3600.0, session=None) -> list[str]:
    """A3M text for each sequence (in order). Raises TimeoutError after ``timeout_s`` seconds,
    including time spent waiting for the server to accept the request."""
    import requests

    from simplefold2 import __version__

    session = session or requests.Session()
    headers = {"User-Agent": f"simplefold2/{__version__}"}
    query = "".join(f">{101 + i}\n{seq}\n" for i, seq in enumerate(sequences))
    mode = "env" if use_env else "all"

    start = time.time()
    deadline = start + timeout_s
    while True:
        r = _with_retries(lambda: session.post(f"{host}/ticket/msa", data={"q": query, "mode": mode},
                                               headers=headers, timeout=60), deadline, "submission")
        ticket = r.json()
        status = ticket.get("status")
        if status in ("RATELIMIT", "UNKNOWN"):
            if time.time() - start + 60 > timeout_s:
                raise TimeoutError(f"The ColabFold MSA server did not accept the request (status {status})")
            log.warning(f"MSA server status {status}; retrying in 60 s")
            time.sleep(60)
            continue
        if status == "MAINTENANCE":
            raise RuntimeError("The ColabFold MSA server is under maintenance; try again later.")
        if status == "ERROR":
            raise RuntimeError(f"The ColabFold MSA server rejected the request: {ticket}")
        break

    while status in ("PENDING", "RUNNING"):
        if time.time() - start > timeout_s:
            raise TimeoutError("ColabFold MSA search timed out")
        time.sleep(poll_s)
        r = _with_retries(lambda: session.get(f"{host}/ticket/{ticket['id']}", headers=headers, timeout=60),
                          deadline, "status request")
        status = r.json().get("status")
    if status != "COMPLETE":
        raise RuntimeError(f"ColabFold MSA search ended with status {status}")

    texts = _with_retries(lambda: session.get(f"{host}/result/download/{ticket['id']}", headers=headers, timeout=600),
                          deadline, "download", parse=_result_texts)
    if RESULT_FILES[0] not in texts:
        raise RuntimeError("ColabFold MSA server returned no uniref.a3m")
    uniref = _split_blocks(texts[RESULT_FILES[0]])
    env = _split_blocks(texts.get(RESULT_FILES[1], ""))
    out = []
    for i in range(len(sequences)):
        a3m = uniref.get(101 + i)
        if a3m is None:
            raise RuntimeError(f"ColabFold MSA server returned no alignment for sequence {i}")
        out.append(_merge_blocks(a3m, env.get(101 + i, "")))
    return out


def fetch_msas(sequences: list[str], out_dir: Path, host: str = DEFAULT_HOST, session=None) -> list[Path]:
    """A3M path for each sequence, searching only sequences without a cached result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"colabfold_{_sequence_key(s)}.a3m" for s in sequences]
    todo = sorted({s for s, p in zip(sequences, paths) if not p.exists()})
    if todo:
        log.warning(
            f"Sending {len(todo)} protein sequence(s) to the ColabFold MSA server at {host} "
            "(third-party service)."
        )
        for seq, a3m in zip(todo, search(todo, host=host, session=session)):
            path = out_dir / f"colabfold_{_sequence_key(seq)}.a3m"
            tmp = path.with_name(path.name + ".part")
            tmp.write_text(a3m)
            tmp.replace(path)  # a complete file or none, for the cache check above
    return paths
