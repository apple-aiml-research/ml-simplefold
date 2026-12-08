#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Started from https://github.com/bytedance/Protenix,
# licensed under Apache License 2.0, Copyright 2024 ByteDance and/or its affiliates.

"""The SimpleFold2 sampler: AF3's diffusion sampler driven by the flow-matching velocity.

AF3 Algorithm 18 (Karras sigma ladder + churn corrector + eta-scaled Euler step), as in
Protenix (``protenix/model/generator.py``).

The EDM denoiser is built from the velocity by an exact change of variables. With the linear
interpolant ``y = t*x1 + (1-t)*x0`` and ``sigma_r = (1-t)/t`` (sigma in units of sigma_data):

    t = 1 / (1 + sigma_r),   y = t * x,   D(x; sigma_r) = y + (1 - t) * v(y, t)

so the network is only ever called on unit-scale ``y``. Everything here is in normalised
coordinates (Angstrom / processor.scale) and the ladder is AF3's bare ratio ladder, so
``processor.scale`` must equal AF3's ``sigma_data`` (16).
"""

import logging

import torch
from einops import repeat
from tqdm import tqdm

from simplefold2.geometry import center_coords

log = logging.getLogger(__name__)

# AF3's Karras ladder: sigma_max and sigma_min (in units of sigma_data) and rho
S_MAX, S_MIN, RHO = 160.0, 4e-4, 7


def karras_sigmas(num_timesteps, s_max=S_MAX, s_min=S_MIN, rho=RHO):
    """AF3's EDM noise ladder in units of ``sigma_data``, with ``sigma_N = 0``.

        sigma_i / sigma_data = (s_max^(1/rho) + (i/N)*(s_min^(1/rho) - s_max^(1/rho)))^rho

    The last entry is set to 0, so that with ``step_scale=1`` the last update lands exactly on
    the denoiser output. Computed in float64 because the power amplifies rounding across the
    160 to 4e-4 span.
    """
    i = torch.arange(num_timesteps + 1, dtype=torch.float64) / float(num_timesteps)
    sigma = (
        s_max ** (1.0 / rho) + i * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))
    ) ** rho
    sigma[-1] = 0.0
    return sigma.to(torch.get_default_dtype())


class SimpleFoldSampler:
    """AF3 Algorithm 18 with an exact EDM-denoiser bridge to the flow velocity:

        x     = sigma_0 * randn
        for (s_last, s_next) in zip(sigmas[:-1], sigmas[1:]):
            x      = centre(x)
            gamma  = gamma_0 if s_next > gamma_min else 0        # gate on the NEXT level
            s_hat  = s_last * (1 + gamma)                        # churn: inflate sigma
            x_n    = x + noise_scale * sqrt(s_hat^2 - s_last^2) * randn
            x_d    = D(x_n, s_hat)                               # denoiser call
            delta  = (x_n - x_d) / s_hat
            x      = x_n + step_scale * (s_next - s_hat) * delta

    ``delta`` uses ``x_n`` rather than ``x``, as Protenix does.

    The encoder latent of the first call is reused for every later step. With
    ``use_self_cond`` the previous step's denoiser output (centred) is fed back as the
    self-conditioning estimate; this costs no extra forward pass.

    Args:
        num_timesteps: number of ladder steps (AF3: 200).
        s_max, s_min, rho: Karras ladder shape (AF3: 160, 4e-4, 7).
        sigma_data: must match ``processor.scale``; used only to convert the Angstrom
            threshold ``gamma_min`` into ladder units.
        gamma_0: churn strength (AF3: 0.8).
        gamma_min: churn is off at or below this sigma, in Angstrom (AF3: 1.0).
        noise_scale: multiplies the churn noise std (AF3: 1.003).
        step_scale: eta, multiplies the Euler step (AF3: 1.5).
        use_self_cond / self_cond_t_min / self_cond_t_max: self-conditioning switch and the
            window on the next step's flow time ``t = 1/(1+sigma)`` in which it is fed back.
        CoM: centre the coordinates before every step.
        progress: show a progress bar.
    """

    def __init__(
        self,
        num_timesteps=200,
        s_max=S_MAX,
        s_min=S_MIN,
        rho=RHO,
        sigma_data=16.0,
        gamma_0=0.8,
        gamma_min=1.0,
        noise_scale=1.003,
        step_scale=1.5,
        use_self_cond=False,
        self_cond_t_min=0.0,
        self_cond_t_max=None,
        CoM=True,
        progress=True,
    ):
        self.use_self_cond = bool(use_self_cond)
        self.self_cond_t_min = float(self_cond_t_min)
        self.self_cond_t_max = None if self_cond_t_max is None else float(self_cond_t_max)
        self.self_condition = False
        self.num_timesteps = int(num_timesteps)
        self.rho = rho
        self.sigma_data = float(sigma_data)
        self.gamma_0 = float(gamma_0)
        self.gamma_min = float(gamma_min)
        self.noise_scale = float(noise_scale)
        self.step_scale = float(step_scale)
        self.CoM = CoM
        self.progress = progress

        # The ladder the loop runs on: sigma / sigma_data, ending at exactly 0.
        self.sigmas = karras_sigmas(self.num_timesteps, s_max, s_min, rho)

    def setup(self, model):
        """Bind the denoiser. Self-conditioning is used only if requested and the model was
        trained with it."""
        self.model_fn = model.forward
        self.self_condition = self.use_self_cond and bool(
            getattr(model, "use_self_conditioning", False)
        )

    def model_step(self, y, t, batch, latent=None, self_cond_pos=None):
        return self.model_fn(
            noised_pos=y,
            t=t,
            feats=batch,
            latent=latent,
            self_cond_pos=self_cond_pos,
        )

    def _self_cond_at(self, t_next):
        """Whether the estimate is fed into the model call that follows ``t_next``."""
        if not self.self_condition or t_next < self.self_cond_t_min:
            return False
        return self.self_cond_t_max is None or t_next <= self.self_cond_t_max

    @torch.no_grad()
    def _denoise(self, x, sigma_r, batch, latent=None, self_cond_pos=None):
        """Exact EDM denoiser ``D(x; sigma_r)`` built from the flow velocity.

        ``t = 1/(1+sigma_r)``, ``y = t*x``, ``D = y + (1-t)*v_theta(y, t)``. Returns
        ``(x_denoised, latent)``.
        """
        t = 1.0 / (1.0 + sigma_r)
        y = t * x
        batched_t = repeat(t, " -> b", b=y.shape[0])
        out = self.model_step(
            y, batched_t, batch, latent=latent, self_cond_pos=self_cond_pos
        )
        v = out["predict_velocity"].float()
        x_denoised = y + (1.0 - t) * v
        return x_denoised, out.get("latent")

    @torch.no_grad()
    def sample(self, noise: torch.Tensor, batch: dict, generator: torch.Generator | None = None) -> dict:
        """Run the ladder from ``noise`` (unit Gaussian, normalised coordinates).

        ``generator`` drives the churn noise; None uses the global RNG.
        """
        sigmas = self.sigmas.to(device=noise.device, dtype=noise.dtype)
        # AF3's gamma_min is in Angstrom; the ladder is a ratio to sigma_data.
        gamma_min_r = self.gamma_min / self.sigma_data

        x = sigmas[0] * noise
        latent = None
        self_cond_pos = None

        n_steps = len(sigmas) - 1
        for i in tqdm(
            range(n_steps),
            desc=f"Sampling (eta={self.step_scale}, rho={self.rho})",
            total=n_steps,
            disable=not self.progress,
        ):
            s_last, s_next = sigmas[i], sigmas[i + 1]

            if self.CoM:
                x = center_coords(x, batch["atom_pad_mask"])

            # churn
            gamma = self.gamma_0 if float(s_next) > gamma_min_r else 0.0
            s_hat = s_last * (1.0 + gamma)
            # Drawn unconditionally, as Protenix does, so the RNG stream is the same even on
            # steps where gamma=0 makes the added noise exactly zero.
            dvar = (s_hat**2 - s_last**2).clamp(min=0.0)
            if generator is None:
                eps = torch.randn_like(x)
            else:
                eps = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
            x_noisy = x + self.noise_scale * torch.sqrt(dvar) * eps

            x_denoised, lat = self._denoise(
                x_noisy, s_hat, batch, latent=latent, self_cond_pos=self_cond_pos
            )
            if i == 0:
                latent = lat

            # eta-scaled Euler step
            delta = (x_noisy - x_denoised) / s_hat
            x = x_noisy + self.step_scale * (s_next - s_hat) * delta

            # self-conditioning: x_denoised is the clean estimate, so this needs no extra call
            t_next = float(1.0 / (1.0 + s_next))
            if self._self_cond_at(t_next):
                self_cond_pos = center_coords(x_denoised, batch["atom_pad_mask"]).detach()
            else:
                self_cond_pos = None

        return {"denoised_coords": x}


def build_sampler(sampler_cls=SimpleFoldSampler, **overrides) -> SimpleFoldSampler:
    """SimpleFoldSampler with self-conditioning on and the settings in ``overrides`` (the
    ``sampler`` section of a model config). ``sampler_cls`` builds a subclass instead (the MLX
    sampler)."""
    return sampler_cls(**{"use_self_cond": True, **overrides})
