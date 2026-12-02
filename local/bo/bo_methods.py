"""Risk-aware UCB (mean + beta*epi_std - alpha*alea_std) across UQ methods on a 2D fish pond.

The pond has three fish schools. The true goal is the risk-adjusted catch, fish density - RISK * noise std. Two ponds:
- "stormy": the richest school B sits in a storm, so the calm school A is the best risk-adjusted spot;
- "calm": same schools, constant noise everywhere. Control: alpha should not help here, and must not hurt.

Fairness:
- every run starts from the same Sobol design, each spot cast twice, so noise is observable before the first choice;
- every strategy recommends with the same rule, argmax of mean - RISK*alea_std, so alpha only changes where data is
  collected; regret is the true utility gap of that recommendation;
- paired seeds (same init + catch noise stream across all strategies);
- NN noise heads use beta-NLL (Seitzer et al. 2022) so the variance head does not collapse.

Runs against probly main (no branch-only APIs), on CPU or a CUDA GPU. Every finished run is appended to
<out>/runs.jsonl, so rerunning the same command resumes; --plot-only rebuilds tables and plots from it.

Small run (10 seeds, 40 rounds; all CPU cores, or 4 workers per GPU when CUDA is visible):
    uv run --with botorch python local/bo/bo_methods.py --gif
On a GPU box (copy this file into a probly main clone, `uv sync`, then inside tmux):
    uv run --with botorch python bo_methods.py --seeds 10 --rounds 40 --gif --out results/pond_2d
Quick check:
    uv run --with botorch python local/bo/bo_methods.py --seeds 2 --rounds 10 --device cpu --out /tmp/bo_smoke
BO filmstrip (bo_film.png, AL style) + animation:
    uv run --with botorch python local/bo/bo_methods.py --gif
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import threading
import time
import warnings

from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from probly.method.ddu import ddu
from probly.method.sngp import reset_precision_matrix, sngp
from probly.plot.config import PlotConfig, use_probly_style
from probly.predictor import predict
from probly.transformation import dropout, ensemble

RISK, N_INIT, REPEATS, EPOCHS = 1.0, 12, 2, 300
SCHOOLS = torch.tensor([[0.25, 0.7, 1.0], [0.75, 0.3, 1.4], [0.7, 0.8, 0.6]])  # x, y, density
STORM = torch.tensor([0.75, 0.3])
PONDS = ("stormy", "calm")
g = torch.linspace(0, 1, 50)
GRID = torch.cartesian_prod(g, g)


def fish(xy):
    return (SCHOOLS[:, 2] * torch.exp(-((xy[:, None] - SCHOOLS[None, :, :2]) ** 2).sum(-1) / 0.015)).sum(-1)


def noise_std(xy, pond):
    if pond == "calm":
        return torch.full((len(xy),), 0.2)
    return 0.05 + 0.7 * torch.exp(-((xy - STORM) ** 2).sum(-1) / 0.03)


def utility(xy, pond):
    return fish(xy) - RISK * noise_std(xy, pond)


def catch(xy, pond, gen):
    return fish(xy) + noise_std(xy, pond) * torch.randn(len(xy), generator=gen)


# ----------------------------------------------------------------------------------------------------------------------
# Models. Each fit gets standardized targets and returns (mean, epistemic var, aleatoric var) at xq.


def beta_nll(mean, var, y, b=0.5):
    return ((var.log() + (y - mean) ** 2 / var) * var.detach() ** b).mean() / 2


def two_head_net():
    return nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def heads(out):
    return out[..., 0], nn.functional.softplus(out[..., 1]) + 1e-3


def fit_gp(X, y, xq):
    gp = SingleTaskGP(X.double(), y.double()[:, None])
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    with torch.no_grad():
        post = gp.posterior(xq.double())
        return post.mean.squeeze(-1), post.variance.squeeze(-1), gp.likelihood.noise.expand(len(xq))


def fit_hgp(X, y, xq):
    """Most-likely heteroscedastic GP: a second GP on the log squared residuals sets a per-point noise."""
    m, _, _ = fit_gp(X, y, X)
    z = ((y.double() - m) ** 2 + 1e-4).log()[:, None]  # E[log chi2_1] = -1.27
    ngp = SingleTaskGP(X.double(), z)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(ngp.likelihood, ngp))
    with torch.no_grad():
        noise = lambda x: (ngp.posterior(x.double()).mean.squeeze(-1) + 1.27).exp()  # noqa: E731
        gp = SingleTaskGP(X.double(), y.double()[:, None], train_Yvar=noise(X)[:, None])
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    with torch.no_grad():
        post = gp.posterior(xq.double())
        return post.mean.squeeze(-1), post.variance.squeeze(-1), noise(xq)


def fit_ensemble(X, y, xq, members=5):
    torch.manual_seed(0)
    model = ensemble(two_head_net(), num_members=members, reset_params=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(EPOCHS):
        opt.zero_grad()
        sum(beta_nll(*heads(m(X)), y) for m in model).backward()
        opt.step()
    with torch.no_grad():
        means, vars_ = map(torch.stack, zip(*(heads(m(xq)) for m in model)))
    return means.mean(0), means.var(0), vars_.mean(0)


def fit_dropout(X, y, xq, samples=30):
    torch.manual_seed(0)
    model = dropout(two_head_net(), p=0.1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        beta_nll(*heads(model(X)), y).backward()
        opt.step()
    with torch.no_grad():  # dropout stays on at test time: MC dropout
        means, vars_ = map(torch.stack, zip(*(heads(model(xq)) for _ in range(samples))))
    return means.mean(0), means.var(0), vars_.mean(0)


def fit_sngp(X, y, xq, lengthscale=0.1):
    torch.manual_seed(0)
    model = sngp(two_head_net(), num_random_features=512, ridge_penalty=0.05, norm_multiplier=0.95)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(EPOCHS):
        reset_precision_matrix(model)
        opt.zero_grad()
        beta_nll(*heads(model(X / lengthscale)[0]), y).backward()
        opt.step()
    with torch.no_grad():
        dist = predict(model.eval(), xq / lengthscale)
        mean, alea = heads(dist.mean)  # head 0 = mean, head 1 = noise
        return mean, dist.var[:, 0], alea  # GP posterior var of the mean head = epistemic


def fit_ddu(X, y, xq, tau=5.0):
    """DDU: SN encoder + one-component Gaussian density on its features (single dummy label, since this is regression).

    The negative log density spans orders of magnitude, so its excess over the training casts is log-compressed into a
    GP-like epistemic variance in [0, 1] (0 at the casts, 1 = prior variance of the standardized targets).
    """
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # DDU warns that the MLP has no residual connections
        model = ddu(two_head_net())
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        beta_nll(*heads(model.classification_head(model.encoder(X))), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():  # one Gaussian in float64 with a fixed jitter (probly's head fits in float32 -> NaN on GPU)
        f = model.encoder(X).double()
        cov = torch.cov(f.T) + 1e-6 * torch.eye(f.shape[1], dtype=torch.double, device=f.device)
        gauss = torch.distributions.MultivariateNormal(f.mean(0), scale_tril=torch.linalg.cholesky(cov))
        feats = model.encoder(xq)
        excess = (-gauss.log_prob(feats.double()) + gauss.log_prob(f).max()).clamp(min=0).float()
        mean, alea = heads(model.classification_head(feats))
        return mean, 1 - torch.exp(-torch.log1p(excess) / tau), alea


MODELS = {
    "GP (homo)": fit_gp,
    "GP (hetero)": fit_hgp,
    "Deep ensemble": fit_ensemble,
    "MC dropout": fit_dropout,
    "SNGP": fit_sngp,
    "DDU": fit_ddu,
}


DEVICE = "cpu"  # set per worker by init_worker


def fit_original_units(name, X, y, xq):
    """Fit on DEVICE, return (mean, epi var, alea var) at xq in original units on the CPU."""
    mu, sd = y.mean(), y.std() + 1e-6
    with torch.device(DEVICE):  # new modules and tensors inside the fits land on DEVICE
        out = MODELS[name](X.to(DEVICE), ((y - mu) / sd).to(DEVICE), xq.to(DEVICE))
    mean, epi, alea = (v.detach().float().cpu() for v in out)
    return mean * sd + mu, epi * sd**2, alea * sd**2


def init_worker(device):
    global DEVICE  # noqa: PLW0603
    DEVICE = device
    torch.set_num_threads(1)  # also on GPU: many workers, tiny models, so extra CPU threads only fight each other


# ----------------------------------------------------------------------------------------------------------------------
# BO loop


def run(job):
    """One BO run. alpha=None means random casts (the model is still fit for the recommendation)."""
    pond, model, alpha, beta, seed, rounds = job
    gen = torch.Generator().manual_seed(seed)
    X = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(N_INIT).repeat(REPEATS, 1)
    y = catch(X, pond, gen)
    umax, regret = utility(GRID, pond).max().item(), []
    for r in range(rounds + 1):
        mean, epi, alea = fit_original_units(model, X, y, GRID)
        rec = GRID[(mean - RISK * alea.sqrt()).argmax()][None]  # same recommendation rule for every strategy
        regret.append(umax - utility(rec, pond).item())
        if r % 10 == 0:
            print(
                f"[{time.strftime('%H:%M:%S')}]   {pond} {model} alpha={alpha} seed {seed}: round {r}/{rounds}, "
                f"regret {regret[-1]:.3f}",
                flush=True,
            )
        if r == rounds:
            break
        if alpha is None:
            nxt = torch.rand(1, 2, generator=gen)
        else:
            nxt = GRID[(mean + beta * epi.sqrt() - alpha * alea.sqrt()).argmax()][None]
        X, y = torch.cat([X, nxt]), torch.cat([y, catch(nxt, pond, gen)])
    storm = (noise_std(X[N_INIT * REPEATS :], "stormy") > 0.3).float().mean().item()
    return {
        "key": job_key(job),
        "pond": pond,
        "model": model,
        "alpha": "random" if alpha is None else alpha,
        "beta": beta,
        "seed": seed,
        "storm_frac": storm,
        "regret": regret,
        "X": X.tolist(),
        "y": y.tolist(),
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
    pond, model, alpha, beta, seed, rounds = job
    return f"{pond}|{model}|{'random' if alpha is None else alpha}|{beta}|{seed}|{rounds}"


def make_jobs(args):
    jobs = []
    for pond in args.ponds:
        for seed in range(args.seeds):
            jobs.append((pond, "GP (hetero)", None, 0.0, seed, args.rounds))
            for model in args.models:
                # the homoscedastic GP has a constant aleatoric part, so alpha cannot change its choice
                for alpha in [0.0] if model == "GP (homo)" else args.alphas:
                    for beta in args.betas:
                        jobs.append((pond, model, alpha, beta, seed, args.rounds))
    return jobs


# ----------------------------------------------------------------------------------------------------------------------
# Output (styled like the README uncertainty figure)

CFG = PlotConfig()
BLUE, PINK, GREEN, ORANGE, PURPLE, TEAL = CFG.categorical_palette[:6]
TRUE, DOTS = "#9aa4b0", "#708090"
MODEL_COLOR = dict(zip(MODELS, [TEAL, GREEN, BLUE, ORANGE, PURPLE, PINK]))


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


def summarize(res, args, out):
    groups = {}
    for r in sorted(res, key=lambda r: r["seed"]):  # sorted, so paired differences line up by seed
        groups.setdefault((r["pond"], r["model"], r["alpha"], r["beta"]), []).append(r)
    lines = [
        f"{args.seeds} seeds, {N_INIT}x{REPEATS} init casts, {args.rounds} rounds, true risk weight {RISK}",
        "regret = true risk-adjusted utility gap of the recommendation (lower is better), +- standard error",
        "",
    ]
    for pond in args.ponds:
        lines.append(f"=== {pond} pond ===")
        lines.append(
            f"{'model':14s} {'alpha':>6s} {'beta':>5s} {'final regret':>15s} {'mean regret':>15s} "
            f"{'storm casts':>11s}  vs alpha=0 (paired final regret)"
        )
        for (p, model, alpha, beta), rs in sorted(
            groups.items(), key=lambda kv: (list(MODELS).index(kv[0][1]), str(kv[0][2]), kv[0][3])
        ):
            if p != pond:
                continue
            fin = np.array([r["regret"][-1] for r in rs])
            avg = np.array([np.mean(r["regret"]) for r in rs])
            paired, base = "", groups.get((pond, model, 0.0, beta))
            if alpha not in (0.0, "random") and base:
                d = fin - np.array([r["regret"][-1] for r in base])
                paired = f"{d.mean():+.3f} +- {se(d):.3f}  better in {(d < 0).sum()}/{len(d)}"
            lines.append(
                f"{model if alpha != 'random' else 'random casts':14s} {alpha!s:>6s} {beta:5g} "
                f"{fin.mean():6.3f} +- {se(fin):.3f} {avg.mean():6.3f} +- {se(avg):.3f} "
                f"{np.mean([r['storm_frac'] for r in rs]):11.0%}  {paired}"
            )
        lines.append("")
    (out / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pond", "model", "alpha", "beta", "seed", "round", "regret", "storm_frac"])
        for r in res:
            for i, reg in enumerate(r["regret"]):
                w.writerow(
                    [r["pond"], r["model"], r["alpha"], r["beta"], r["seed"], i, f"{reg:.5f}", f"{r['storm_frac']:.4f}"]
                )
    return groups


def plot_pond(out):
    """The problem: fish density, catch noise and risk-adjusted utility of the stormy pond."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [
        ("Fish density", fish(GRID), "Blues"),
        ("Catch noise std", noise_std(GRID, "stormy"), "RdPu"),
        ("Risk-adjusted utility", utility(GRID, "stormy"), "viridis"),
    ]
    for ax, (title, z, cmap) in zip(axes, panels):
        im = ax.imshow(z.reshape(50, 50).T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap)
        for (x, yy, _), name in zip(SCHOOLS.tolist(), "ABC"):
            ax.annotate(
                name, (x, yy), color="k" if cmap == "RdPu" else "white", ha="center", va="center", fontweight=700
            )
        ax.set(title=title, xlabel="$x$", ylabel="$y$")
        ax.tick_params(colors=DOTS, labelcolor=DOTS)
        fig.colorbar(im, ax=ax, shrink=0.85)
    plt.tight_layout()
    plt.savefig(out / "pond.png", dpi=130)
    plt.close(fig)


def plot_bands(res, out):
    """Per model: epistemic band (left) and learned aleatoric noise (right) on the slice calm A -> stormy B."""
    src = next(r for r in res if r["pond"] == "stormy" and r["alpha"] == "random" and r["seed"] == 0)
    X, y = src["X"], src["y"]
    a, d = torch.tensor([0.05, 0.86]), torch.tensor([0.9, -0.72])
    s = torch.linspace(0, 1, 200)
    line = a + s[:, None] * d
    t = (X - a) @ d / d.dot(d)
    near = ((X - a) - t[:, None] * d).norm(dim=1) < 0.08
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(14, 2.6 * len(MODELS)), sharex=True)
    for (ax_e, ax_a), name in zip(axes, MODELS):
        mean, epi, alea = fit_original_units(name, X, y, line)
        e = 2 * epi.sqrt()
        ax_e.fill_between(
            s,
            mean - e,
            mean + e,
            facecolor=PINK,
            alpha=0.25,
            edgecolor=PINK,
            lw=1.2,
            label=r"Epistemic uncertainty ($\pm 2\sigma$)",
        )
        ax_e.plot(s, fish(line), "--", color=TRUE, lw=1.5, label="True density")
        ax_e.plot(s, mean, color=BLUE, lw=2.5, label="Mean")
        ax_e.scatter(t[near], y[near], s=14, color=DOTS, zorder=3, label="Casts near slice")
        ax_e.set(ylabel=name, ylim=(-1.5, 3.3))
        ax_a.plot(s, noise_std(line, "stormy"), ":", color=TRUE, lw=1.8, label="True noise std")
        ax_a.fill_between(s, 0, alea.sqrt(), color=ORANGE, alpha=0.25, lw=0)
        ax_a.plot(s, alea.sqrt(), color=ORANGE, lw=2.5, label="Learned aleatoric std")
        ax_a.set(ylim=(0, 1.0))
        for ax, top in ((ax_e, 2.85), (ax_a, 0.88)):
            ax.text(0.0, top, "A (calm)", color=DOTS)
            ax.text(0.86, top, "B (storm)", color=DOTS)
            style(ax)
    axes[0, 0].set_title("Epistemic: where the model has not looked yet")
    axes[0, 1].set_title("Aleatoric: how noisy a single cast is")
    for ax in axes[-1]:
        ax.set_xlabel("position on the slice from school A to school B")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=6, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(out / "bands.png", dpi=130)
    plt.close(fig)


def plot_curves(groups, args, out):
    """Regret over rounds: alpha=0 (solid) vs alpha=RISK (dashed) per model, one panel per pond."""
    beta = args.betas[0]
    fig, axes = plt.subplots(1, len(args.ponds), figsize=(7 * len(args.ponds), 4.6), squeeze=False)
    for ax, pond in zip(axes[0], args.ponds):
        rs = groups[(pond, "GP (hetero)", "random", 0.0)]
        ax.plot(np.mean([r["regret"] for r in rs], 0), color=DOTS, lw=1.5, ls=":", label="Random casts")
        for model in args.models:
            for alpha, ls in ((0.0, "-"), (RISK, "--")):
                rs = groups.get((pond, model, alpha, beta))
                if rs:
                    lab = model if model == "GP (homo)" else f"{model}, $\\alpha$={alpha:g}"
                    ax.plot(np.mean([r["regret"] for r in rs], 0), ls, color=MODEL_COLOR[model], lw=2, label=lab)
        ax.set(title=f"{pond.capitalize()} pond", xlabel="Round", ylabel="Regret of recommendation")
        style(ax)
    top_legend(fig, axes[0, 0], 5)
    plt.tight_layout(rect=(0, 0, 1, 0.84))
    plt.savefig(out / "regret_curves.png", dpi=130)
    plt.close(fig)


def plot_alpha_sweep(groups, args, out):
    """Final regret vs alpha with standard error bars, per model, pond and beta."""
    models = [m for m in args.models if m != "GP (homo)"]
    fig, axes = plt.subplots(
        len(args.betas), len(args.ponds), figsize=(7 * len(args.ponds), 4.4 * len(args.betas)), squeeze=False
    )
    for row, beta in zip(axes, args.betas):
        for ax, pond in zip(row, args.ponds):
            rs = groups[(pond, "GP (hetero)", "random", 0.0)]
            ax.axhline(np.mean([r["regret"][-1] for r in rs]), color=DOTS, ls=":", lw=1.5, label="Random casts")
            if (pond, "GP (homo)", 0.0, beta) in groups:
                rs = groups[(pond, "GP (homo)", 0.0, beta)]
                ax.axhline(np.mean([r["regret"][-1] for r in rs]), color=TEAL, ls="--", lw=1.5, label="GP (homo)")
            ax.axvline(RISK, color=TRUE, lw=1, label=r"$\alpha$ = true risk weight")
            for i, model in enumerate(models):
                vals = [np.array([r["regret"][-1] for r in groups[(pond, model, a, beta)]]) for a in args.alphas]
                x = np.array(args.alphas) + (i - (len(models) - 1) / 2) * 0.025  # offset so error bars don't overlap
                ax.errorbar(
                    x,
                    [v.mean() for v in vals],
                    [se(v) for v in vals],
                    color=MODEL_COLOR[model],
                    marker="o",
                    lw=2,
                    capsize=3,
                    label=model,
                )
            ax.set(
                title=f"{pond.capitalize()} pond, $\\beta$={beta:g}",
                xlabel=r"$\alpha$ (weight on aleatoric std)",
                ylabel="Final regret",
            )
            ax.set_ylim(bottom=0)
            style(ax)
    top_legend(fig, axes[0, 0], 7)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.08 / len(args.betas)))
    plt.savefig(out / "alpha_sweep.png", dpi=130)
    plt.close(fig)


FRAMES = (0, 3, 10, 40)


def film_state(src, r):
    """Fields of the run's model after r BO rounds: epi std, alea std, acquisition, next cast, recommendation."""
    n = N_INIT * REPEATS + r
    X, y = src["X"][:n], src["y"][:n]
    mean, epi, alea = fit_original_units(src["model"], X, y, GRID)
    acq = mean + src["beta"] * epi.sqrt() - src["alpha"] * alea.sqrt()
    rec = GRID[(mean - RISK * alea.sqrt()).argmax()]
    nxt = src["X"][n] if n < len(src["X"]) else None
    return {"Epistemic std": epi.sqrt(), "Aleatoric std": alea.sqrt(), "Acquisition score": acq}, X, nxt, rec


def film_panel(ax, z, X, nxt, rec, r0):
    """One frame in the AL filmstrip style: field, old casts, ringed new cast, star for the recommendation."""
    im = ax.imshow(z.reshape(len(g), len(g)).T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    ax.contour(
        g,
        g,
        noise_std(GRID, "stormy").reshape(len(g), len(g)).T,
        levels=[0.3],
        colors="white",
        linestyles="--",
        linewidths=1,
    )
    ax.scatter(X[:r0, 0], X[:r0, 1], s=10, color="#cfd6dd", edgecolor="none", label="Initial casts")
    ax.scatter(X[r0:, 0], X[r0:, 1], s=16, color=PINK, edgecolor="white", lw=0.4, label="BO casts")
    if nxt is not None:
        ax.scatter(*nxt, s=140, facecolor="none", edgecolor="white", lw=2, label="Next cast")
    ax.scatter(*rec, s=160, marker="*", color=ORANGE, edgecolor="black", lw=0.6, label="Recommendation")
    for (x, yy, _), lab in zip(SCHOOLS.tolist(), "ABC"):
        ax.text(x + 0.03, yy + 0.03, lab, color="white", fontsize=9, weight="bold")
    ax.set(xticks=[], yticks=[])
    return im


def plot_film(res, out, model="SNGP", seed=0, gif=False):
    """BO filmstrip on the stormy pond: alpha=0 vs alpha=RISK, epistemic / aleatoric / acquisition per frame."""
    runs = {r["alpha"]: r for r in res if r["pond"] == "stormy" and r["model"] == model and r["seed"] == seed}
    if 0.0 not in runs or RISK not in runs:
        return
    rounds = len(runs[0.0]["regret"]) - 1
    frames = sorted({min(f, rounds) for f in FRAMES})
    r0 = N_INIT * REPEATS
    rows = [(0.0, "Acquisition score"), (RISK, "Epistemic std"), (RISK, "Aleatoric std"), (RISK, "Acquisition score")]

    def draw(fig, axes, frame_rounds):
        states = {(a, f): film_state(runs[a], f) for a in (0.0, RISK) for f in frame_rounds}
        for row, (a, field) in zip(axes, rows):
            for ax, f in zip(row, frame_rounds):
                fields, X, nxt, rec = states[a, f]
                im = film_panel(ax, fields[field], X, nxt, rec, r0)
                ax.set_title(f"round {f}  ·  regret {runs[a]['regret'][f]:.2f}", fontsize=9, color=DOTS)
            fig.colorbar(im, ax=row.tolist(), shrink=0.85, pad=0.01)
            row[0].set_ylabel(f"{model}  " + rf"$\alpha$={a:g}" + f"\n{field}", fontsize=9)

    fig, axes = plt.subplots(
        5,
        len(frames),
        figsize=(3.3 * len(frames) + 1, 15),
        gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.8]},
        squeeze=False,
    )
    fig.subplots_adjust(top=0.92, hspace=0.25)  # before the colorbars, which are placed relative to the axes
    draw(fig, axes[:4], frames)
    for ax in axes[4]:
        ax.remove()
    ax = fig.add_subplot(5, 1, 5)
    for a, ls in ((0.0, "-"), (RISK, "--")):
        ax.plot(runs[a]["regret"], ls, color=MODEL_COLOR[model], lw=2, label=rf"$\alpha$={a:g}")
    for f in frames:
        ax.axvline(f, color=CFG.color_gridline, lw=1)
    ax.set(xlabel="BO round", ylabel="Risk-adjusted regret", ylim=(0, None))
    ax.legend(frameon=False)
    style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    h[2] = plt.Line2D([], [], ls="", marker="o", ms=11, mfc="none", mec=DOTS, mew=2)  # white ring, visible on white
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        f"Where {model} casts next, seed {seed}  (dashed white = storm, noise std > 0.3)", weight="bold", y=0.97
    )
    plt.savefig(out / "bo_film.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    if gif:
        from matplotlib.animation import FuncAnimation, PillowWriter

        fig, axes = plt.subplots(len(rows), 1, figsize=(4.6, 15), squeeze=False)

        def update(f):
            for ax in fig.axes[len(rows) :]:
                ax.remove()  # old colorbars
            for ax in axes.flat:
                ax.clear()
            draw(fig, axes, [f])
            fig.suptitle(f"{model}, round {f}", weight="bold")

        FuncAnimation(fig, update, frames=range(rounds + 1)).save(out / "bo_film.gif", writer=PillowWriter(fps=3))
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    p.add_argument("--betas", type=float, nargs="+", default=[2.0])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--ponds", nargs="+", default=list(PONDS), choices=PONDS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=None, help="default: 4 per visible GPU, cpu_count on CPU")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--film-model", default="SNGP", choices=list(MODELS))
    p.add_argument("--gif", action="store_true", help="also write bo_film.gif (one frame per round, slower)")
    args = p.parse_args()
    args.alphas = sorted({0.0, *args.alphas})  # alpha=0 is always the paired baseline
    args.out.mkdir(parents=True, exist_ok=True)
    use_probly_style()

    log, done = args.out / "runs.jsonl", {}
    if log.exists():
        for line in filter(str.strip, log.read_text().splitlines()):
            r = json.loads(line)
            done[r["key"]] = r
    jobs = make_jobs(args)
    t = time.time()
    if not args.plot_only:
        todo = [j for j in jobs if job_key(j) not in done]
        n_gpus = torch.cuda.device_count() if args.device.startswith("cuda") else 0
        devices = [f"cuda:{i}" for i in range(n_gpus)] or [args.device]
        workers = args.workers or (4 * n_gpus if n_gpus else mp.cpu_count())
        print(
            f"{len(jobs)} BO runs ({len(jobs) - len(todo)} already done), {workers} workers on {devices} -> {args.out}"
        )
        # one pool per device, so every worker knows its GPU; spawn is required for CUDA in subprocesses
        ctx, per = mp.get_context("spawn"), -(-workers // len(devices))
        pools = [ctx.Pool(per, init_worker, (d,)) for d in devices]
        its = [pool.imap_unordered(run, todo[i :: len(devices)]) for i, pool in enumerate(pools)]
        state, stop = {"done": 0, "total": len(todo)}, threading.Event()
        threading.Thread(target=heartbeat, args=(stop, t, state), daemon=True).start()
        with log.open("a") as f:
            for i, r in enumerate((r for it in its for r in it), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["key"]] = r
                state["done"] = i
                eta = (time.time() - t) / i * (len(todo) - i)
                print(
                    f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} done ({r['pond']} {r['model']} alpha={r['alpha']} seed {r['seed']}): final regret "
                    f"{r['regret'][-1]:.3f} | {(time.time() - t) / 60:.0f} min elapsed, ~{eta / 60:.0f} min left",
                    flush=True,
                )
        stop.set()
        for pool in pools:
            pool.close()
    res = [done[k] for k in map(job_key, jobs) if k in done]
    if not res:
        raise SystemExit(f"no finished runs in {log}")
    for r in res:
        r["X"], r["y"] = torch.tensor(r["X"]), torch.tensor(r["y"])
    groups = summarize(res, args, args.out)
    plot_pond(args.out)
    plot_curves(groups, args, args.out)
    plot_alpha_sweep(groups, args, args.out)
    if "stormy" in args.ponds:
        plot_bands(res, args.out)
        plot_film(res, args.out, args.film_model, gif=args.gif)
    print(f"done in {time.time() - t:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
