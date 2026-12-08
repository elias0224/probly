"""Risk-aware Bayesian optimization in higher dimensions (mean + beta*epi_std - alpha*alea_std), built for a GPU box.

Generalizes bo_methods.py (2D fish pond) to d dimensions. Maximize the true utility u(x) = f(x) - RISK * noise_std(x)
on [0,1]^d. Problems:
- pond: three fish schools lifted to d dims, storm on the richest school B, so the calm school A wins risk-adjusted;
- hartmann6: negated Hartmann6, storm on the global optimum, so the second mode wins risk-adjusted;
- lake: the BO group's 2D fishing lake (janniscx/probly, posterior-model-acqf, 10_fishing_lake.py): a calm basin holds
  the most fish, a noisy river mouth fewer, so risk-aware and risk-unaware agree; replicates their single-seed demo;
- hpo: risk-aware hyperparameter tuning of a FashionMNIST CNN, the training seed is the noise (hpo_problem.py);
- drill: deep-sea oil drilling in 3D (east, north, target depth). Profit = oil if the well hits, minus a drilling cost
  that grows with depth. The richest reservoir lies under a salt dome where 40% of wells come up dry, so its noise is
  a non-Gaussian hit-or-miss (Bernoulli) rather than a Gaussian: a test of the models' Gaussian aleatoric heads.

Models: as bo_methods.py, plus "SNGP (skip)", the BO group's SNGP recipe (scaled inputs concatenated with a
down-weighted residual MLP before the RFF GP layer, 256 features, ridge 0.5, MSE warm-up then Gaussian NLL).

Fairness (same as bo_methods.py): same Sobol init (each spot cast twice) and catch-noise stream per seed for every
strategy; every strategy recommends argmax(mean - RISK*alea_std); regret = true utility gap of the recommendation;
a random-casts baseline is fit with the hetero GP; homoscedastic GP only with alpha=0; beta-NLL for NN noise heads.
Inference runs against probly main (no branch-only APIs). Needs botorch.

Search: by default (--search acqf) the probly models also pick the next cast with optimize_acqf (10 restarts, 512 raw
samples) on their mean + beta*epi_std - alpha*alea_std, so they differ from the BoTorch strategies only in the
surrogate; --search cands uses the old Sobol + perturbation candidate set instead.

Standard BoTorch competitors (optimize_acqf on [0,1]^d; recommendation rule unchanged):
- BoTorch qLogNEI: homo GP + qLogNEI, the risk-unaware default for noisy BO (alpha=0 only);
- BoTorch UCB: homo GP + UCB, isolates gradient optimizer vs our candidate set relative to GP (homo) (alpha=0 only);
- BoTorch hetero qLogNEI: hetero GP + qLogNEI, noise-aware but risk-unaware (alpha=0 only);
- BoTorch RAHBO: hetero GP + mean + beta*sigma_f - alpha*sqrt(noise(x)), Makarova et al. 2021 (swept over alpha);
- BoTorch TuRBO: TuRBO-1 trust region (Eriksson et al. 2019), homo GP + qLogNEI inside the region (alpha=0 only).
Disable them with a bare `--botorch` (no names).

On the GPU machine:
    git clone https://github.com/pwhofman/probly && cd probly && uv sync
    # copy bo_highdim.py into the clone, then inside tmux:
    uv run --with botorch python bo_highdim.py --problem pond --dim 10 --out results/pond_d10
    uv run --with botorch python bo_highdim.py --problem hartmann6 --out results/hartmann6
Every finished run is appended to <out>/runs.jsonl; rerunning the same command resumes. Rebuild tables and plots only:
    uv run --with botorch python bo_highdim.py --problem pond --dim 10 --out results/pond_d10 --plot-only
Head-to-head in high dims, best probly model vs the strongest BoTorch strategies. --embed 100 hides the 6-dim problem
in the first 6 of 100 inputs (easy for a per-input GP lengthscale); --rotate hides it in 6 random orthogonal
directions, where every input matters a little (the useful directions are combinations of inputs):
    for ROT in "" --rotate; do for P in "--problem hartmann6" "--problem pond --dim 6"; do
        uv run --with botorch python bo_highdim.py $P --embed 100 $ROT --models SNGP --alphas 1 \
            --botorch "BoTorch RAHBO" "BoTorch TuRBO" "BoTorch qLogNEI"
    done; done
Quick check:
    uv run --with botorch python bo_highdim.py --seeds 2 --rounds 4 --epochs 50 --device cpu --out /tmp/bo_smoke
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import re
import threading
import time
import warnings

from botorch.acquisition import AcquisitionFunction, UpperConfidenceBound
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.test_functions import Hartmann
from gpytorch.mlls import ExactMarginalLogLikelihood
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from probly.method.ddu import ddu
from probly.method.sngp import reset_precision_matrix, sngp
from probly.plot.config import PlotConfig, use_probly_style
from probly.predictor import predict
from probly.transformation import dropout, ensemble

RISK, REPEATS, EPOCHS = 1.0, 2, 500
DRILL_NOISE = 0.05  # measurement noise on a well's profit, on top of the dry-hole risk
EVAL_EVERY = 10  # expensive problems (hpo) score the recommendation only every this many rounds
N_SOBOL, N_PERTURB, N_TOP, PERTURB_STD = 8192, 2048, 16, 0.05
DENSITY = (1.0, 1.4, 0.6)  # schools A, B, C of the pond
HARTMANN_OPT = (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573)


# ----------------------------------------------------------------------------------------------------------------------
# Problems


class Problem:
    """True density f, noise std, and known good points (used as L-BFGS starts and for sanity checks)."""

    def __init__(self, name, dim):
        self.name, self.d = name, dim
        if name == "pond":
            self.width = 0.1 * dim**0.5  # grows with sqrt(d) so the bumps do not vanish in high d
            self.storm_w, self.storm_amp = 0.12 * dim**0.5, 0.7
            # redraw until the schools are separate bumps and A lies outside the storm on B. Without this, d=2 put A
            # and B 0.09 apart (width 0.14): one merged blob in the storm, so there was no calm school to find.
            # The first draw already passes in d=10, so that layout is unchanged.
            rng = np.random.default_rng(1234)
            while True:
                c = torch.tensor(rng.uniform(0.15, 0.85, (3, dim)))
                gaps = torch.pdist(c)
                storm_at_a = self.storm_amp * torch.exp(-((c[0] - c[1]) ** 2).sum() / (2 * self.storm_w**2))
                if gaps.min() >= 2.5 * self.width and storm_at_a < 0.05:
                    break
            self.centers = c
            self.storm_c = self.centers[1]
            self.known = self.centers
        elif name == "drill":
            # reservoirs at (east, north, depth): salt dome (rich, but the trap is uncertain: many dry holes),
            # shelf (shallow, small, reliable), deep (reliable, but drilling that far costs). Gross oil per reservoir:
            self.d, self.gross = 3, torch.tensor([2.0, 0.8, 1.2], dtype=torch.double)
            self.res = torch.tensor([[0.7, 0.3, 0.6], [0.25, 0.7, 0.3], [0.5, 0.8, 0.85]], dtype=torch.double)
            self.dome, self.known = torch.tensor([0.7, 0.3], dtype=torch.double), self.res
        elif name == "lake":  # the BO group's lake, their densities and noise verbatim
            self.d, self.basin, self.mouth = 2, torch.tensor([0.72, 0.68]), torch.tensor([0.2, 0.25])
            self.storm_c, self.storm_w, self.storm_amp = self.mouth.double(), 0.18, 0.4
            self.known = torch.stack([self.basin, self.mouth]).double()
        else:
            self.d = 6
            self.hart = Hartmann(dim=6, negate=True).double()
            self.storm_c, self.storm_w, self.storm_amp = torch.tensor(HARTMANN_OPT), 0.15, 0.5
            self.known = self.storm_c[None]

    def drill_parts(self, x):
        """Gross oil if the well hits, probability of a dry hole (set by the dome, at any depth), drilling cost."""
        r, g = self.res.to(x), self.gross.to(x)
        gross = (g * torch.exp(-((x[:, None] - r[None]) ** 2).sum(-1) / (2 * 0.12**2))).sum(-1)
        p_dry = 0.05 + 0.35 * torch.exp(-((x[:, :2] - self.dome.to(x)) ** 2).sum(-1) / (2 * 0.15**2))
        return gross, p_dry, 0.3 * x[:, 2]

    def fish(self, x):
        if self.name == "drill":  # expected profit
            gross, p_dry, cost = self.drill_parts(x)
            return (1 - p_dry) * gross - cost
        if self.name == "hartmann6":
            return -self.hart._evaluate_true(x.double()).to(x.dtype)  # skips the box check: rotated points may leave it
        if self.name == "lake":
            bump = lambda c: torch.exp(-((x - c.to(x)) ** 2).sum(-1) / (2 * 0.15**2))  # noqa: E731
            return 0.1 + 0.9 * bump(self.basin) + 0.6 * bump(self.mouth)
        c = self.centers.to(x.dtype)
        d2 = ((x[:, None] - c[None]) ** 2).sum(-1)
        return (torch.tensor(DENSITY, dtype=x.dtype) * torch.exp(-d2 / (2 * self.width**2))).sum(-1)

    def noise_std(self, x):
        if self.name == "drill":  # std of hit-or-miss oil plus a small measurement noise
            gross, p_dry, _ = self.drill_parts(x)
            return (p_dry * (1 - p_dry) * gross**2 + DRILL_NOISE**2).sqrt()
        d2 = ((x - self.storm_c.to(x.dtype)) ** 2).sum(-1)
        floor = 0.03 if self.name == "lake" else 0.05
        return floor + self.storm_amp * torch.exp(-d2 / (2 * self.storm_w**2))

    def utility(self, x):
        return self.fish(x) - RISK * self.noise_std(x)

    def catch(self, x, gen):
        if self.name == "drill":  # one well per point: the oil is there or it is not
            gross, p_dry, cost = self.drill_parts(x)
            hit = (torch.rand(len(x), generator=gen) >= p_dry.float().cpu()).to(x)
            return hit * gross - cost + DRILL_NOISE * torch.randn(len(x), generator=gen).to(x)
        return self.fish(x) + self.noise_std(x) * torch.randn(len(x), generator=gen)

    def storm_frac(self, x, y):  # noqa: ARG002
        return (self.noise_std(x) > 0.3).float().mean().item()


class Embedded:
    """A k-dim problem hidden in [0,1]^D: on the first k inputs, or (rotate) on k random orthogonal directions.

    Rotated, every input matters a little and no input alone, so a per-input lengthscale (ARD) cannot switch inputs
    off; the useful directions are combinations of inputs, as for shape control points or mixture ratios.
    """

    def __init__(self, prob, D, rotate=False):
        self.base, self.name, self.d, self.k = prob, f"{prob.name}-{'rot' if rotate else 'in'}{D}", D, prob.d
        g = torch.Generator().manual_seed(4321)
        self.Q = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.double))[0][:, : self.k] if rotate else None
        pad = torch.zeros(len(prob.known), D - prob.d, dtype=torch.double)
        self.known = 0.5 + torch.cat([prob.known.double() - 0.5, pad], 1) @ (
            torch.eye(D, dtype=torch.double) if not rotate else self._full_q()
        )
        assert ((self.known >= 0) & (self.known <= 1)).all(), "embedded optimum leaves the box"

    def _full_q(self):  # preimage: x = 0.5 + Q (z - 0.5) for the k-dim point z
        return torch.cat([self.Q.T, torch.zeros(self.d - self.k, self.d, dtype=torch.double)])

    def proj(self, x):
        return x[..., : self.k] if self.Q is None else 0.5 + (x - 0.5) @ self.Q.to(x)

    def fish(self, x):
        return self.base.fish(self.proj(x))

    def noise_std(self, x):
        return self.base.noise_std(self.proj(x))

    def utility(self, x):
        return self.base.utility(self.proj(x))

    def catch(self, x, gen):
        return self.base.catch(self.proj(x), gen)

    def storm_frac(self, x, y):
        return self.base.storm_frac(self.proj(x), y)


@lru_cache
def make_problem(name, dim):
    """`name` may carry an embedding: "hartmann6-in100" (first 6 of 100 inputs) or "hartmann6-rot100" (rotated)."""
    if name == "hpo":
        from hpo_problem import HPO  # noqa: PLC0415  (needs torchvision, only for this problem)

        return HPO(RISK)
    m = re.fullmatch(r"(\w+?)-(in|rot)(\d+)", name)
    return Embedded(Problem(m[1], dim), int(m[3]), m[2] == "rot") if m else Problem(name, dim)


def solve_umax(prob, n_starts=64):
    """Multi-start L-BFGS-B on the true utility, including the known centers/optima as starts."""
    starts = torch.cat(
        [
            prob.known,
            torch.rand(
                n_starts - len(prob.known), prob.d, generator=torch.Generator().manual_seed(0), dtype=torch.double
            ),
        ]
    )
    best_u, best_x = -1e9, None
    for s in starts.numpy():

        def neg(x):
            t = torch.tensor(x, dtype=torch.double, requires_grad=True)
            u = -prob.utility(t[None])[0]
            u.backward()
            return u.item(), t.grad.numpy()

        r = minimize(neg, s, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * prob.d)
        if -r.fun > best_u:
            best_u, best_x = -r.fun, torch.tensor(r.x)
    return best_u, best_x


def sanity_check(prob):
    if getattr(prob, "expensive", False):
        print(f"[{prob.name}] no closed-form optimum: the regret column holds the risk-adjusted loss (umax = 0)")
        return 0.0
    umax, xs = solve_umax(prob)
    xd = xs[None].double()
    print(
        f"[{prob.name}, d={prob.d}] umax = {umax:.4f} (f = {prob.fish(xd).item():.4f}, "
        f"noise = {prob.noise_std(xd).item():.4f})"
    )
    u = torch.rand(100_000, prob.d, generator=torch.Generator().manual_seed(1), dtype=torch.double)
    print(f"  fraction of 100k uniform samples with fish > 0.1: {(prob.fish(u) > 0.1).double().mean().item():.4f}")
    if prob.name == "pond":
        dist = (prob.centers - xs).norm(dim=1)
        print(f"  distance of argmax to schools A/B/C: {[round(v, 3) for v in dist.tolist()]} (width {prob.width:.3f})")
        print(f"  school gaps {[round(v, 3) for v in torch.pdist(prob.centers).tolist()]} (AB, AC, BC)")
        # the optimum must be at A itself (not between A and B) and calm, or the problem tests nothing risk-related
        assert dist.argmin() == 0 and dist[0] < 0.25 * prob.width, "risk-adjusted optimum is not at school A"
        assert prob.noise_std(xs[None]).item() < 0.1, "risk-adjusted optimum is in the storm"
        print(
            f"  utility at A {prob.utility(prob.centers[:1]).item():.3f} vs at B {prob.utility(prob.centers[1:2]).item():.3f}"
        )
    elif prob.name == "lake":
        dist = (xs - prob.basin.double()).norm().item()
        print(f"  argmax is {dist:.3f} from the basin")
        assert dist < 0.05, "risk-adjusted optimum is not at the basin"
    elif prob.name == "drill":
        dist = (prob.res - xs).norm(dim=1)
        print(f"  distance of argmax to dome/shelf/deep: {[round(v, 3) for v in dist.tolist()]}")
        for lab, c in zip(("dome", "shelf", "deep"), prob.res, strict=True):
            print(f"  {lab}: expected profit {prob.fish(c[None]).item():.3f}, std {prob.noise_std(c[None]).item():.3f}, "
                  f"utility {prob.utility(c[None]).item():.3f}")
        assert dist.argmin() == 2 and dist[2] < 0.1, "risk-adjusted optimum is not at the deep reservoir"
        assert prob.fish(prob.res[:1]).item() > prob.fish(xs[None]).item(), "the dome must be the risk-unaware pick"
    else:
        x_opt = prob.known[0]
        dist = (xs - x_opt).norm().item()
        print(
            f"  global optimum f = {prob.fish(x_opt[None]).item():.4f}, utility there {prob.utility(x_opt[None]).item():.4f}; "
            f"argmax is {dist:.3f} away from it"
        )
        assert dist > 0.3 and umax > prob.utility(x_opt[None]).item(), (
            "risk-adjusted optimum is still the global optimum"
        )
    return umax


# ----------------------------------------------------------------------------------------------------------------------
# Models. fit(X, y, dev) takes standardized targets and returns pred(xq) -> (mean, epistemic var, aleatoric var).


def beta_nll(mean, var, y, b=0.5):
    return ((var.log() + (y - mean) ** 2 / var) * var.detach() ** b).mean() / 2


def two_head_net(d, width=128):
    return nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))


def heads(out):
    return out[..., 0], nn.functional.softplus(out[..., 1]) + 1e-3


def fit_gp(X, y, dev):
    gp = SingleTaskGP(X.double().to(dev), y.double().to(dev)[:, None])
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            post = gp.posterior(xq.double().to(dev))
            return post.mean.squeeze(-1), post.variance.squeeze(-1), gp.likelihood.noise.expand(len(xq))

    pred.gp = gp
    return pred


def fit_hgp(X, y, dev):
    """Most-likely heteroscedastic GP: a second GP on the log squared residuals sets a per-point noise."""
    Xd, yd = X.double().to(dev), y.double().to(dev)
    m = fit_gp(X, y, dev)(X)[0]
    ngp = SingleTaskGP(Xd, ((yd - m) ** 2 + 1e-4).log()[:, None])  # E[log chi2_1] = -1.27
    fit_gpytorch_mll(ExactMarginalLogLikelihood(ngp.likelihood, ngp))

    def noise(x):  # differentiable in x (RAHBO optimizes through it)
        return (ngp.posterior(x.double().to(dev)).mean.squeeze(-1) + 1.27).exp()

    gp = SingleTaskGP(Xd, yd[:, None], train_Yvar=noise(X).detach()[:, None])
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            post = gp.posterior(xq.double().to(dev))
            return post.mean.squeeze(-1), post.variance.squeeze(-1), noise(xq)

    pred.gp, pred.noise = gp, noise
    return pred


def fit_ensemble(X, y, dev, members=5):
    torch.manual_seed(0)
    X, y = X.to(dev), y.to(dev)
    model = ensemble(two_head_net(X.shape[1]), num_members=members, reset_params=True).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(EPOCHS):
        opt.zero_grad()
        sum(beta_nll(*heads(m(X)), y) for m in model).backward()
        opt.step()

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            means, vars_ = map(torch.stack, zip(*(heads(m(xq.to(dev))) for m in model)))
            return means.mean(0), means.var(0), vars_.mean(0)

    return pred


def fit_dropout(X, y, dev, samples=30):
    torch.manual_seed(0)
    X, y = X.to(dev), y.to(dev)
    model = dropout(two_head_net(X.shape[1]), p=0.1).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        beta_nll(*heads(model(X)), y).backward()
        opt.step()

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):  # dropout stays on at test time: MC dropout
            means, vars_ = map(torch.stack, zip(*(heads(model(xq.to(dev))) for _ in range(samples))))
            return means.mean(0), means.var(0), vars_.mean(0)

    return pred


def fit_sngp(X, y, dev):
    torch.manual_seed(0)
    X, y = X.to(dev), y.to(dev)
    ls = 0.1 * (X.shape[1] / 2) ** 0.5  # 0.1 in 2D
    model = sngp(two_head_net(X.shape[1]), num_random_features=512, ridge_penalty=0.05, norm_multiplier=0.95).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(EPOCHS):
        reset_precision_matrix(model)
        opt.zero_grad()
        beta_nll(*heads(model(X / ls)[0]), y).backward()
        opt.step()

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            dist = predict(model.eval(), xq.to(dev) / ls)
            mean, alea = heads(dist.mean)  # head 0 is the mean, head 1 the noise
            return mean, dist.var[:, 0], alea

    return pred


class SkipNet(nn.Module):
    """The BO group's SNGPNet (janniscx/probly, posterior-model-acqf, bo/PosteriorModelMethods.ipynb).

    The last layer sees the scaled inputs themselves next to a down-weighted residual MLP, so distances in feature space
    follow distances in input space (bi-Lipschitz) and the RFF GP layer's epistemic variance grows away from the casts.
    Their input scale 5 on [0,1]^2 is a lengthscale of 0.2; it grows with sqrt(d) like the problems' bump widths.
    """

    def __init__(self, d, hidden=64, res_weight=0.1):
        super().__init__()
        self.ls, self.res_weight = 0.2 * (d / 2) ** 0.5, res_weight
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(d + hidden, 2)

    def forward(self, x):
        z = (x - 0.5) / self.ls
        return self.head(torch.cat([z, self.res_weight * self.body(z)], dim=-1))


def fit_sngp_skip(X, y, dev, warmup=0.25):
    """Their training too: Adam 5e-3, MSE on the mean for the first quarter of the steps, then Gaussian NLL."""
    torch.manual_seed(0)
    X, y = X.to(dev), y.to(dev)
    model = sngp(SkipNet(X.shape[1]), num_random_features=256, ridge_penalty=0.5).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    model.train()
    for step in range(EPOCHS):
        reset_precision_matrix(model)
        opt.zero_grad()
        mean, var = heads(model(X)[0])
        loss = (
            nn.functional.mse_loss(mean, y) if step < warmup * EPOCHS else nn.functional.gaussian_nll_loss(mean, y, var)
        )
        loss.backward()
        opt.step()

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            dist = predict(model.eval(), xq.to(dev))
            mean, alea = heads(dist.mean)
            return mean, dist.var[:, 0], alea

    return pred


def fit_ddu(X, y, dev, tau=5.0):
    """DDU: SN encoder + one-component Gaussian density on its features (single dummy label, since this is regression).

    The negative log density spans orders of magnitude, so its excess over the training casts is log-compressed into a
    GP-like epistemic variance in [0, 1] (0 at the casts, 1 = prior variance of the standardized targets).
    """
    torch.manual_seed(0)
    X, y = X.to(dev), y.to(dev)
    model = ddu(two_head_net(X.shape[1])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        beta_nll(*heads(model.classification_head(model.encoder(X))), y).backward()
        opt.step()
    model.eval()
    # one Gaussian on the features in float64 with a small fixed jitter: probly's GaussianMixtureHead.fit builds its
    # Cholesky factors in float32 and picks the smallest working jitter, which gives NaN densities on these
    # near-singular feature covariances (few casts, 128 dims)
    with torch.no_grad():
        f = model.encoder(X).double()
        cov = torch.cov(f.T) + 1e-6 * torch.eye(f.shape[1], dtype=torch.double, device=dev)
        gauss = torch.distributions.MultivariateNormal(f.mean(0), scale_tril=torch.linalg.cholesky(cov))
        ref = -gauss.log_prob(f).max()

    def pred(xq, grad=False):
        with torch.set_grad_enabled(grad):
            feats = model.encoder(xq.to(dev))
            excess = (-gauss.log_prob(feats.double()) - ref).clamp(min=0).float()
            mean, alea = heads(model.classification_head(feats))
            return mean, 1 - torch.exp(-torch.log1p(excess) / tau), alea

    return pred


MODELS = {
    "GP (homo)": fit_gp,
    "GP (hetero)": fit_hgp,
    "Deep ensemble": fit_ensemble,
    "MC dropout": fit_dropout,
    "SNGP": fit_sngp,
    "DDU": fit_ddu,
    "SNGP (skip)": fit_sngp_skip,
}


def fit_original_units(name, X, y, dev):
    """Fit on standardized targets; returned pred(xq) gives CPU float32 (mean, epi var, alea var) in original units."""
    mu, sd = y.mean(), y.std() + 1e-6
    pred = MODELS[name](X, (y - mu) / sd, dev)

    def f(xq):
        # chunks: a GP posterior on all ~10k candidates at once builds their full joint covariance (~0.8 GB)
        outs = [[v.detach().float().cpu() for v in pred(c)] for c in xq.split(1024)]
        mean, epi, alea = (torch.cat(v) for v in zip(*outs))
        bad = ~(mean.isfinite() & epi.isfinite() & alea.isfinite())
        if bad.any():  # never recommend or pick a NaN point; say which model did it
            print(f"WARNING {name}: {int(bad.sum())}/{len(bad)} non-finite predictions, treated as worst", flush=True)
            mean, epi, alea = mean.masked_fill(bad, -1e6), epi.masked_fill(bad, 0.0), alea.masked_fill(bad, 1e6)
        return mean * sd + mu, epi * sd**2, alea * sd**2

    pred.name = name
    f.inner = pred  # BoTorch strategies work on the standardized-unit models directly
    return f


# ----------------------------------------------------------------------------------------------------------------------
# BoTorch strategies: name -> surrogate used for fitting and for the recommendation

BOTORCH = {
    "BoTorch qLogNEI": "GP (homo)",
    "BoTorch UCB": "GP (homo)",
    "BoTorch hetero qLogNEI": "GP (hetero)",
    "BoTorch RAHBO": "GP (hetero)",
    "BoTorch TuRBO": "GP (homo)",
}
ALL = [*MODELS, *BOTORCH]


class RAHBO(AcquisitionFunction):
    """mean + beta*sigma_f - alpha*sqrt(noise(x)) with the noise-GP prediction (Makarova et al. 2021)."""

    def __init__(self, gp, noise, alpha, beta):
        super().__init__(gp)
        self.noise, self.alpha, self.beta = noise, alpha, beta

    def forward(self, X):  # b x 1 x d -> b
        post = self.model.posterior(X)
        return (
            post.mean[..., 0, 0] + self.beta * post.variance[..., 0, 0].sqrt() - self.alpha * self.noise(X[:, 0]).sqrt()
        )


class ProblyUCB(AcquisitionFunction):
    """mean + beta*epi_std - alpha*alea_std of any probly/GP surrogate, so it can use the same optimize_acqf as BoTorch.

    Common random numbers: the RNG is reset on every call, so MC dropout is a deterministic function of x.
    """

    def __init__(self, pred, alpha, beta, dev):
        super().__init__(nn.Module())
        self.pred, self.alpha, self.beta, self.dev = pred, alpha, beta, dev

    def forward(self, X):  # b x 1 x d -> b
        cuda = [torch.device(self.dev)] if str(self.dev).startswith("cuda") else []
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(0)
            mean, epi, alea = self.pred(X[:, 0].float(), grad=True)
        acq = (mean + self.beta * epi.clamp_min(1e-12).sqrt() - self.alpha * alea.sqrt()).double()
        if not acq.isfinite().all():  # botorch's start-point sampler crashes on NaN
            print(
                f"WARNING {getattr(self.pred, 'name', '?')}: non-finite acquisition values, treated as worst",
                flush=True,
            )
            acq = torch.nan_to_num(acq, nan=-1e6, posinf=-1e6, neginf=-1e6)
        return acq


def probly_next(inner, alpha, beta, d, dev):
    """Next point for a probly model from optimize_acqf on [0,1]^d (same settings as the BoTorch strategies)."""
    bounds = torch.stack(
        [torch.zeros(d, dtype=torch.double, device=dev), torch.ones(d, dtype=torch.double, device=dev)]
    )
    x, _ = optimize_acqf(ProblyUCB(inner, alpha, beta, dev), bounds, q=1, num_restarts=10, raw_samples=512)
    return x.detach().float().cpu()


def turbo_update(tr, y_best, y_new, d):
    """TuRBO-1 trust-region length update (success_tol=3, failure_tol=max(4, d), restart below 0.5**7)."""
    success = y_new > y_best + 1e-3 * abs(y_best)
    tr["succ"], tr["fail"] = (tr["succ"] + 1, 0) if success else (0, tr["fail"] + 1)
    if tr["succ"] == 3:
        tr["L"], tr["succ"] = min(2 * tr["L"], 1.6), 0
    if tr["fail"] == max(4, d):
        tr["L"], tr["fail"] = tr["L"] / 2, 0
    if tr["L"] < 0.5**7:
        tr["L"] = 0.8


def botorch_next(model, inner, X, alpha, beta, dev, tr):
    """Next point from optimize_acqf on the fit BoTorch model (standardized-y units); TuRBO restricts to its region."""
    gp, d = inner.gp, X.shape[1]
    Xd = X.double().to(dev)
    lb, ub = torch.zeros(d, dtype=torch.double, device=dev), torch.ones(d, dtype=torch.double, device=dev)
    if model == "BoTorch TuRBO":
        with torch.no_grad():
            center = Xd[gp.posterior(Xd).mean[:, 0].argmax()]
        ls = gp.covar_module.lengthscale.detach()[0]
        w = ls / ls.mean()
        w = w / w.log().mean().exp()  # prod(w) = 1
        lb, ub = (center - w * tr["L"] / 2).clamp(0, 1), (center + w * tr["L"] / 2).clamp(0, 1)
    if model == "BoTorch UCB":
        acq = UpperConfidenceBound(gp, beta=beta**2)  # BoTorch uses sqrt(beta)*sigma
    elif model == "BoTorch RAHBO":
        acq = RAHBO(gp, inner.noise, alpha, beta)
    else:
        acq = qLogNoisyExpectedImprovement(gp, X_baseline=Xd, prune_baseline=True)
    x, _ = optimize_acqf(acq, torch.stack([lb, ub]), q=1, num_restarts=10, raw_samples=512)
    return x.float().cpu()


# ----------------------------------------------------------------------------------------------------------------------
# BO loop


def candidates(pred, X, seed, rnd):
    """Sobol points plus Gaussian perturbations of the observed points with the best risk-adjusted score."""
    mean, _, alea = pred(X)
    top = X[(mean - RISK * alea.sqrt()).topk(min(N_TOP, len(X))).indices]
    g = torch.Generator().manual_seed(seed * 100_003 + rnd)  # separate from the catch-noise stream
    sob = torch.quasirandom.SobolEngine(X.shape[1], scramble=True, seed=seed * 100_003 + rnd).draw(N_SOBOL)
    pert = top[torch.randint(len(top), (N_PERTURB,), generator=g)] + PERTURB_STD * torch.randn(
        N_PERTURB, X.shape[1], generator=g
    )
    return torch.cat([sob, pert.clamp(0, 1)])


def run(job):
    """One BO run. alpha=None means random casts (the model is still fit for the recommendation)."""
    problem, dim, model, alpha, beta, seed, rounds, umax, dev, epochs, search = job
    global EPOCHS
    EPOCHS = epochs  # spawned workers re-import this module, so pass it through the job
    warnings.filterwarnings("ignore")
    prob = make_problem(problem, dim)
    expensive = getattr(prob, "expensive", False)
    if expensive:
        prob.device = dev  # hpo trains its CNNs on the worker's device
    d, n_init = prob.d, 2 * getattr(prob, "k", prob.d) + 2  # init budget from the active dims
    t0 = time.time()
    gen = torch.Generator().manual_seed(seed)
    X = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n_init).repeat(REPEATS, 1)
    y = prob.catch(X, gen)
    regret, tr = [], {"L": 0.8, "succ": 0, "fail": 0}
    for r in range(rounds + 1):
        pred = fit_original_units(BOTORCH.get(model, model), X, y, dev)
        cands = candidates(pred, X, seed, r)
        mx, ex, ax = pred(X)
        mc, ec, ac = pred(cands)
        allx, score = torch.cat([X, cands]), torch.cat([mx, mc]) - RISK * torch.cat([ax, ac]).sqrt()
        # same rule for every strategy. An expensive problem (hpo: 5 trainings per score) is scored every
        # EVAL_EVERY rounds and at the end; the curve holds the last score in between.
        if not expensive or r % EVAL_EVERY == 0 or r == rounds:
            regret.append(umax - prob.utility(allx[score.argmax()][None]).item())
        else:
            regret.append(regret[-1])
        if r % 10 == 0:
            print(
                f"[{time.strftime('%H:%M:%S')}]   {problem} d={d} {model} alpha={alpha} seed {seed}: round {r}/{rounds}, "
                f"regret {regret[-1]:.3f}, {time.time() - t0:.0f}s",
                flush=True,
            )
        if r == rounds:
            break
        if alpha is None:
            nxt = torch.rand(1, d, generator=gen)
        elif model in BOTORCH:
            torch.manual_seed(seed * 100_003 + r)
            nxt = botorch_next(model, pred.inner, X, alpha, beta, dev, tr)
        elif search == "acqf":
            torch.manual_seed(seed * 100_003 + r)
            nxt = probly_next(pred.inner, alpha, beta, d, dev)
        else:
            nxt = cands[(mc + beta * ec.sqrt() - alpha * ac.sqrt()).argmax()][None]
        ynew = prob.catch(nxt, gen)
        if model == "BoTorch TuRBO":
            turbo_update(tr, y.max().item(), ynew.item(), d)
        X, y = torch.cat([X, nxt]), torch.cat([y, ynew])
    storm = prob.storm_frac(X[n_init * REPEATS :], y[n_init * REPEATS :])
    return {
        "key": job_key(job),
        "umax": umax,  # main() drops stored runs whose problem has changed since
        "model": model,
        "alpha": "random" if alpha is None else alpha,
        "beta": beta,
        "seed": seed,
        "storm_frac": storm,
        "regret": regret,
        "seconds": time.time() - t0,
    }


def heartbeat(stop, t, state, every=300):
    """Print a 'still running' line every few minutes, so a long run with no finished jobs yet is visibly alive."""
    while not stop.wait(every):
        print(
            f"[{time.strftime('%H:%M:%S')}] still running: {state['done']}/{state['total']} runs done, "
            f"{(time.time() - t) / 60:.0f} min elapsed",
            flush=True,
        )


def job_key(job):
    problem, dim, model, alpha, beta, seed, rounds = job[:7]
    key = f"{problem}|{dim}|{model}|{'random' if alpha is None else alpha}|{beta}|{seed}|{rounds}"
    probly_search = alpha is not None and model in MODELS
    return f"{key}|{job[10]}" if probly_search else key  # BoTorch strategies and random casts do not search


def make_jobs(args, umax, devices):
    jobs = []
    name = f"{args.problem}-{'rot' if args.rotate else 'in'}{args.embed}" if args.embed else args.problem
    for seed in range(args.seeds):
        base = (name, args.dim, "GP (hetero)", None, 0.0, seed, args.rounds)
        jobs.append(base)
        for model in args.models:
            # the homoscedastic GP has a constant aleatoric part, so alpha cannot change its choice
            for alpha in [0.0] if model == "GP (homo)" else args.alphas:
                for beta in args.betas:
                    jobs.append((name, args.dim, model, alpha, beta, seed, args.rounds))
        for model in args.botorch:
            for alpha in args.alphas if model == "BoTorch RAHBO" else [0.0]:
                for beta in args.betas:
                    jobs.append((name, args.dim, model, alpha, beta, seed, args.rounds))
    return [(*j, umax, devices[i % len(devices)], args.epochs, args.search) for i, j in enumerate(jobs)]


def init_worker(cpu):  # noqa: ARG001
    torch.set_num_threads(1)  # also on GPU: many workers, tiny models, so extra CPU threads only fight each other


# ----------------------------------------------------------------------------------------------------------------------
# Output (styled like bo_methods.py)

CFG = PlotConfig()
BLUE, PINK, GREEN, ORANGE, PURPLE, TEAL = CFG.categorical_palette[:6]
TRUE, DOTS = "#9aa4b0", "#708090"
ORANGE2, DARK = CFG.categorical_palette[6], "#37474f"
MODEL_COLOR = dict(zip(MODELS, [TEAL, GREEN, BLUE, ORANGE, PURPLE, PINK, "#8d6e63"]))
BO_STYLE = {
    "BoTorch qLogNEI": (ORANGE2, "-.", "s"),
    "BoTorch UCB": (DARK, "-.", "^"),
    "BoTorch hetero qLogNEI": (PINK, "-.", "D"),
    "BoTorch RAHBO": (PINK, "--", "o"),
    "BoTorch TuRBO": (ORANGE2, ":", "v"),
}
MODEL_COLOR.update({k: v[0] for k, v in BO_STYLE.items()})
PROBLY = ("Deep ensemble", "MC dropout", "SNGP", "DDU", "SNGP (skip)")  # DDU was missing: drawn as BoTorch / GP


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(DOTS)
    ax.tick_params(colors=DOTS, labelcolor=DOTS)
    ax.grid(color=CFG.color_gridline, lw=0.6)
    ax.set_axisbelow(True)


def top_legend(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.0))


def se(a):
    return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0


def summarize(res, args, out, title):
    groups = {}
    for r in sorted(res, key=lambda r: r["seed"]):
        groups.setdefault((r["model"], r["alpha"], r["beta"]), []).append(r)
    final = lambda rs: {r["seed"]: r["regret"][-1] for r in rs}  # noqa: E731
    meaning = (
        f"regret column = risk-adjusted validation loss (mean + {RISK:g} std over 5 held-out training seeds) of the "
        f"recommended hyperparameters, scored every {EVAL_EVERY} rounds (lower is better); storm casts = diverged "
        "trainings, +- standard error"
        if args.problem == "hpo"
        else "regret = true risk-adjusted utility gap of the recommendation (lower is better), +- standard error"
    )
    lines = [
        f"{title}: up to {args.seeds} seeds, {2 * args.dim + 2}x{REPEATS} init "
        f"casts, {args.rounds} rounds, true risk weight {RISK}",
        meaning,
        "",
        f"{'model':23s} {'alpha':>6s} {'beta':>5s} {'n':>3s} {'final regret':>15s} {'mean regret':>15s} "
        f"{'storm casts':>11s}  vs alpha=0 (paired final regret)",
    ]
    for (model, alpha, beta), rs in sorted(
        groups.items(), key=lambda kv: (ALL.index(kv[0][0]), str(kv[0][1]), kv[0][2])
    ):
        fin = np.array([r["regret"][-1] for r in rs])
        avg = np.array([np.mean(r["regret"]) for r in rs])
        paired, base = "", groups.get((model, 0.0, beta))
        if alpha not in (0.0, "random") and base:
            f0, f1 = final(base), final(rs)
            d = np.array([f1[s] - f0[s] for s in f1 if s in f0])
            if len(d):
                paired = f"{d.mean():+.3f} +- {se(d):.3f}  better in {(d < 0).sum()}/{len(d)}"
        lines.append(
            f"{model if alpha != 'random' else 'random casts':23s} {alpha!s:>6s} {beta:5g} {len(rs):3d} "
            f"{fin.mean():6.3f} +- {se(fin):.3f} {avg.mean():6.3f} +- {se(avg):.3f} "
            f"{np.mean([r['storm_frac'] for r in rs]):11.0%}  {paired}"
        )
    fins = {k: np.array([r["regret"][-1] for r in rs]) for k, rs in groups.items()}
    ranked = sorted(((v.mean(), se(v), k) for k, v in fins.items()), key=lambda t: t[0])
    lines += ["", "Ranking by final regret (mean +- SE)"]
    lines += [
        f"{i:2d}. {('random casts' if k[1] == 'random' else k[0]):23s} alpha={k[1]!s:>6s} beta={k[2]:g}  "
        f"{m:.3f} +- {s:.3f}"
        for i, (m, s, k) in enumerate(ranked, 1)
    ]
    (out / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem", "model", "alpha", "beta", "seed", "round", "regret", "storm_frac"])
        for r in res:
            for i, reg in enumerate(r["regret"]):
                w.writerow(
                    [
                        args.problem,
                        r["model"],
                        r["alpha"],
                        r["beta"],
                        r["seed"],
                        i,
                        f"{reg:.5f}",
                        f"{r['storm_frac']:.4f}",
                    ]
                )
    return groups


def plot_curves(groups, args, out, title):
    """Regret over rounds: alpha=0 (solid) vs alpha=RISK (dashed) per model."""
    beta = args.betas[0]
    fig, ax = plt.subplots(figsize=(8, 5))
    if ("GP (hetero)", "random", 0.0) in groups:
        rs = groups[("GP (hetero)", "random", 0.0)]
        ax.plot(np.mean([r["regret"] for r in rs], 0), color=DOTS, lw=1.5, ls=":", label="Random casts")
    for model in args.models:
        for alpha, ls in ((0.0, "-"), (RISK, "--")):
            rs = groups.get((model, alpha, beta))
            if rs and not (model == "GP (homo)" and alpha != 0.0):
                lab = model if model == "GP (homo)" else f"{model}, $\\alpha$={alpha:g}"
                ax.plot(np.mean([r["regret"] for r in rs], 0), ls, color=MODEL_COLOR[model], lw=2, label=lab)
    for model in args.botorch:
        alpha = RISK if model == "BoTorch RAHBO" else 0.0
        rs = groups.get((model, alpha, beta))
        if rs:
            c, ls, mk = BO_STYLE[model]
            ax.plot(
                np.mean([r["regret"] for r in rs], 0),
                ls,
                color=c,
                lw=2,
                marker=mk,
                ms=4,
                markevery=max(1, args.rounds // 8),
                label=f"{model}, $\\alpha$={alpha:g}" if alpha else model,
            )
    ax.set(title=title, xlabel="Round", ylabel="Regret of recommendation")
    style(ax)
    top_legend(fig, ax, 3)
    plt.tight_layout(rect=(0, 0, 1, 0.72))
    plt.savefig(out / "regret_curves.png", dpi=130)
    plt.close(fig)


def plot_alpha_sweep(groups, args, out, title):
    """Final regret vs alpha with standard error bars, per model and beta."""
    models = [m for m in args.models if m != "GP (homo)"] + [m for m in args.botorch if m == "BoTorch RAHBO"]
    fig, axes = plt.subplots(len(args.betas), 1, figsize=(8, 4.6 * len(args.betas)), squeeze=False)
    for ax, beta in zip(axes[:, 0], args.betas):
        if ("GP (hetero)", "random", 0.0) in groups:
            rs = groups[("GP (hetero)", "random", 0.0)]
            ax.axhline(np.mean([r["regret"][-1] for r in rs]), color=DOTS, ls=":", lw=1.5, label="Random casts")
        if ("GP (homo)", 0.0, beta) in groups:
            rs = groups[("GP (homo)", 0.0, beta)]
            ax.axhline(np.mean([r["regret"][-1] for r in rs]), color=TEAL, ls="--", lw=1.5, label="GP (homo)")
        for m in args.botorch:
            if m != "BoTorch RAHBO" and (m, 0.0, beta) in groups:
                c, ls, _ = BO_STYLE[m]
                ax.axhline(np.mean([r["regret"][-1] for r in groups[(m, 0.0, beta)]]), color=c, ls=ls, lw=1.5, label=m)
        ax.axvline(RISK, color=TRUE, lw=1, label=r"$\alpha$ = true risk weight")
        for i, model in enumerate(models):
            pts = [
                (a, np.array([r["regret"][-1] for r in groups[(model, a, beta)]]))
                for a in args.alphas
                if (model, a, beta) in groups
            ]
            x = (
                np.array([a for a, _ in pts]) + (i - (len(models) - 1) / 2) * 0.025
            )  # offset so error bars don't overlap
            ax.errorbar(
                x,
                [v.mean() for _, v in pts],
                [se(v) for _, v in pts],
                color=MODEL_COLOR[model],
                marker="o",
                lw=2,
                capsize=3,
                label=model,
            )
        ax.set(title=f"{title}, $\\beta$={beta:g}", xlabel=r"$\alpha$ (weight on aleatoric std)", ylabel="Final regret")
        ax.set_ylim(bottom=0)
        style(ax)
    top_legend(fig, axes[0, 0], 3)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.27 / len(args.betas)))
    plt.savefig(out / "alpha_sweep.png", dpi=130)
    plt.close(fig)


def plot_ranking(groups, out, title):
    """Final regret (mean +- SE) per strategy at its best (alpha, beta); probly-based models vs BoTorch/GP."""
    best = {}
    for (model, alpha, beta), rs in groups.items():
        v, model = np.array([r["regret"][-1] for r in rs]), "Random casts" if alpha == "random" else model
        if model not in best or v.mean() < best[model][0]:
            best[model] = (v.mean(), se(v), alpha)
    items = sorted(best.items(), key=lambda kv: -kv[1][0])  # best strategy at the top of the barh
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1.5))
    col = lambda m: DOTS if m == "Random casts" else PURPLE if m in PROBLY else TEAL  # noqa: E731
    labels = [
        m
        if v[2] == "random" or (m in ("GP (homo)", *BO_STYLE) and m != "BoTorch RAHBO")
        else f"{m}, $\\alpha$={v[2]:g}"
        for m, v in items
    ]
    ax.barh(
        range(len(items)),
        [v[0] for _, v in items],
        xerr=[v[1] for _, v in items],
        color=[col(m) for m, _ in items],
        capsize=3,
    )
    ax.set_yticks(range(len(items)), labels)
    ax.set(title=title, xlabel="Final regret (mean $\\pm$ SE, best $\\alpha$)")
    style(ax)
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (PURPLE, TEAL)],
        labels=["probly-based", "BoTorch / GP"],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
    )
    plt.tight_layout()
    plt.savefig(out / "ranking.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problem", choices=("pond", "hartmann6", "lake", "hpo", "drill"), default="pond")
    p.add_argument("--dim", type=int, default=10, help="pond dimension (hartmann6 is 6, lake 2, hpo 3)")
    p.add_argument("--embed", type=int, default=0, help="hide the problem in this many inputs (0: no embedding)")
    p.add_argument("--rotate", action="store_true", help="with --embed: hide the problem in rotated directions")
    p.add_argument(
        "--search",
        choices=("acqf", "cands"),
        default="acqf",
        help="how probly models pick the next cast: optimize_acqf like BoTorch (fair) or the old candidate set",
    )
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    p.add_argument("--betas", type=float, nargs="+", default=[2.0])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument(
        "--botorch",
        nargs="*",
        default=list(BOTORCH),
        choices=list(BOTORCH),
        help="BoTorch strategies; a bare --botorch disables them",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=None, help="default: 4 per visible GPU, cpu_count on CPU")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    args.dim = {"hartmann6": 6, "lake": 2, "hpo": 3, "drill": 3}.get(args.problem, args.dim)
    if args.problem == "hpo" and args.embed:
        raise SystemExit("--embed is not supported for hpo")
    args.alphas = sorted({0.0, *args.alphas})  # alpha=0 is always the paired baseline
    if args.embed and args.embed <= args.dim:
        raise SystemExit("--embed must be larger than the problem dimension")
    if args.rotate and not args.embed:
        raise SystemExit("--rotate needs --embed")
    emb = f"_{'rot' if args.rotate else 'in'}{args.embed}" if args.embed else ""
    args.out = args.out or Path(__file__).parent / "highdim" / f"{args.problem}_d{args.dim}{emb}"
    args.out.mkdir(parents=True, exist_ok=True)
    use_probly_style()
    log, title = (
        args.out / "runs.jsonl",
        f"{args.problem}, d={args.dim}"
        + (f" {'rotated ' if args.rotate else ''}in {args.embed}" if args.embed else ""),
    )

    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                done[json.loads(line)["key"]] = json.loads(line)
    t = time.time()
    if not args.plot_only:
        umax = sanity_check(make_problem(args.problem, args.dim))
        if args.problem == "hpo":
            from hpo_problem import download  # noqa: PLC0415

            download()
        stale = [k for k, r in done.items() if "umax" in r and abs(r["umax"] - umax) > 1e-6]
        if stale:  # the problem changed (e.g. the pond layout fix): rerun those instead of mixing problems
            print(f"dropping {len(stale)} stored runs of a different problem (umax != {umax:.4f}), rerunning them")
            for k in stale:
                del done[k]
        n_gpus = torch.cuda.device_count() if args.device.startswith("cuda") else 0
        devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus else [args.device]
        workers = args.workers or (4 * n_gpus if n_gpus else mp.cpu_count())
        jobs = make_jobs(args, umax, devices)
        todo = [j for j in jobs if job_key(j) not in done]
        print(
            f"{len(jobs)} BO runs ({len(jobs) - len(todo)} already done), {workers} workers on {devices} -> {args.out}"
        )
        state, stop = {"done": 0, "total": len(todo)}, threading.Event()
        threading.Thread(target=heartbeat, args=(stop, t, state), daemon=True).start()
        with mp.get_context("spawn").Pool(workers, init_worker, (not n_gpus,)) as pool, log.open("a") as f:
            for i, r in enumerate(pool.imap_unordered(run, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["key"]] = r
                state["done"] = i
                eta = (time.time() - t) / i * (len(todo) - i)
                print(
                    f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} done ({r['model']} alpha={r['alpha']} seed {r['seed']}): final regret "
                    f"{r['regret'][-1]:.3f} | {(time.time() - t) / 60:.0f} min elapsed, ~{eta / 60:.0f} min left",
                    flush=True,
                )
        stop.set()
    wanted = {job_key(j) for j in make_jobs(args, 0.0, ["cpu"])}
    res = [r for k, r in done.items() if k in wanted]
    if not res:
        raise SystemExit(f"no finished runs in {log}")
    groups = summarize(res, args, args.out, title)
    plot_curves(groups, args, args.out, title)
    plot_alpha_sweep(groups, args, args.out, title)
    plot_ranking(groups, args.out, title)
    print(f"done in {time.time() - t:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
