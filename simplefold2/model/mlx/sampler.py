#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""The SimpleFold2 sampler with its loop in MLX.

Schedule and settings are those of the PyTorch ``simplefold2.model.sampler.SimpleFoldSampler``
(see there for the algorithm). The per-step scalars are computed in float32, as in the PyTorch
loop.
"""

import mlx.core as mx
import numpy as np
from tqdm import tqdm

from simplefold2.model import sampler as torch_sampler


def center_coords(atom_coords, atom_mask):
    """Subtract the masked centroid. atom_coords (B, N, 3), atom_mask (B, N)."""
    mask = atom_mask[:, :, None].astype(atom_coords.dtype)
    return atom_coords - mx.sum(atom_coords * mask, axis=1, keepdims=True) / mx.sum(mask, axis=1, keepdims=True)


class SimpleFoldSampler(torch_sampler.SimpleFoldSampler):
    """``SimpleFoldSampler`` for an MLX denoiser.

    ``noise_fn(shape)`` in ``sample`` returns unit Gaussian noise as an MLX array: drawing it
    from a ``torch.Generator`` as the PyTorch loop does gives the same noise for the same seed.
    ``compile``: compile the denoiser call of the steps that reuse the encoder latent.
    """

    def __init__(self, *args, compile=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.compile = compile

    def setup(self, model):
        self.model_fn = model
        self.self_condition = self.use_self_cond and bool(getattr(model, "use_self_conditioning", False))

    def _denoise(self, x, sigma_r, batch, latent=None, self_cond_pos=None, step=None):
        """Exact EDM denoiser ``D(x; sigma_r) = y + (1-t) v(y, t)``, ``t = 1/(1+sigma_r)``,
        ``y = t x``. ``step(y, t, self_cond_pos)``, if given, replaces the model call (the
        compiled call that reuses ``latent``). Returns ``(x_denoised, latent)``."""
        t = np.float32(1.0) / (np.float32(1.0) + sigma_r)
        y = float(t) * x
        batched_t = mx.full((y.shape[0],), float(t), dtype=mx.float32)
        if step is not None:
            v = step(y, batched_t, self_cond_pos)
        else:
            out = self.model_step(y, batched_t, batch, latent=latent, self_cond_pos=self_cond_pos)
            v, latent = out["predict_velocity"], out.get("latent")
        x_denoised = y + float(np.float32(1.0) - t) * v.astype(mx.float32)
        return x_denoised, latent

    def _cached_step(self, batch, latent):
        def step(y, t, self_cond_pos):
            return self.model_step(y, t, batch, latent=latent, self_cond_pos=self_cond_pos)["predict_velocity"]

        return mx.compile(step)

    def sample(self, noise, batch: dict, noise_fn) -> dict:
        """Run the ladder from ``noise`` (unit Gaussian, normalised coordinates); ``noise_fn``
        draws the churn noise."""
        sigmas = self.sigmas.float().numpy()
        # AF3's gamma_min is in Angstrom; the ladder is a ratio to sigma_data.
        gamma_min_r = self.gamma_min / self.sigma_data
        mask = batch["atom_pad_mask"]

        x = float(sigmas[0]) * noise
        latent = None
        self_cond_pos = None
        step = None

        n_steps = len(sigmas) - 1
        for i in tqdm(
            range(n_steps),
            desc=f"Sampling (eta={self.step_scale}, rho={self.rho})",
            total=n_steps,
            disable=not self.progress,
        ):
            s_last, s_next = sigmas[i], sigmas[i + 1]

            if self.CoM:
                x = center_coords(x, mask)

            # churn
            gamma = self.gamma_0 if float(s_next) > gamma_min_r else 0.0
            s_hat = s_last * np.float32(1.0 + gamma)
            # drawn on every step, as in the PyTorch loop
            dvar = max(s_hat * s_hat - s_last * s_last, np.float32(0.0))
            eps = noise_fn(x.shape)
            x_noisy = x + float(np.float32(self.noise_scale) * np.sqrt(dvar)) * eps

            x_denoised, lat = self._denoise(
                x_noisy, s_hat, batch, latent=latent, self_cond_pos=self_cond_pos,
                step=step if self_cond_pos is not None else None,
            )
            if i == 0:
                latent = lat
                if self.compile:
                    step = self._cached_step(batch, latent)

            # eta-scaled Euler step
            delta = (x_noisy - x_denoised) / float(s_hat)
            x = x_noisy + float(np.float32(self.step_scale) * (s_next - s_hat)) * delta

            # self-conditioning: x_denoised is the clean estimate, so this needs no extra call
            t_next = float(np.float32(1.0) / (np.float32(1.0) + s_next))
            if self._self_cond_at(t_next):
                self_cond_pos = center_coords(x_denoised, mask)
            else:
                self_cond_pos = None
            mx.eval(x if self_cond_pos is None else [x, self_cond_pos])

        return {"denoised_coords": x}


def build_sampler(**overrides) -> SimpleFoldSampler:
    """MLX ``SimpleFoldSampler`` with self-conditioning on and the settings in ``overrides``."""
    return torch_sampler.build_sampler(sampler_cls=SimpleFoldSampler, **overrides)
