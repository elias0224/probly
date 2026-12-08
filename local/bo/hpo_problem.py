"""Risk-aware hyperparameter tuning: a small FashionMNIST CNN as a BO problem for bo_highdim.py (--problem hpo).

Ported from the BO group's fork (janniscx/probly, branch hyperparameter-tuning, examples/bayesian_optimization/
hyperparameter_tuning.py and pytorch_training.py by Jannis Christ): same CNN, same SGD with momentum 0.9, same search
space and the same divergence cap. What changes is the framing. There the objective was one training run per
configuration; here the training seed is the catch noise, so a configuration has a mean validation loss and a
seed-to-seed spread. The best runs of the group sat at lr ~ 0.05, close to the learning rates that diverge, where the
spread is large: risk-aware BO should prefer a configuration that is good for every seed.

Search space x in [0,1]^3 -> (log10 lr in [-3.5, -0.5], log10 weight decay in [-6, -2], dropout in [0, 0.5]).
Catch y = -(best validation loss over the epochs) of one training run with a fresh seed (maximized, like the pond).
Scoring a recommendation: retrain it with EVAL_SEEDS fixed held-out seeds (the same seeds for every strategy) and report
its risk-adjusted validation loss  mean + RISK * std  (lower is better; there is no known optimum, so bo_highdim.py
reports this value in its regret column, with umax = 0).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

LOWER = torch.tensor([-3.5, -6.0, 0.0], dtype=torch.double)
UPPER = torch.tensor([-0.5, -2.0, 0.5], dtype=torch.double)
DIVERGED_LOSS = math.log(10)  # cross-entropy of a uniform guess, the score of a diverged run
EPOCHS, BATCH, TRAIN_SUBSET, VAL_SIZE = 2, 128, 20_000, 10_000
EVAL_SEEDS = 5  # held-out training seeds used to score a recommendation
DATA_DIR = Path(__file__).resolve().parent / "data"


class GarmentClassifier(nn.Module):
    """LeNet-style CNN from the PyTorch tutorial, as in the group's pytorch_training.py."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(1, 6, 5), nn.Conv2d(6, 16, 5)
        self.fc1, self.fc2, self.fc3 = nn.Linear(16 * 4 * 4, 120), nn.Linear(120, 84), nn.Linear(84, 10)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2).flatten(1)
        x = self.dropout(F.relu(self.fc2(F.relu(self.fc1(x)))))
        return self.fc3(x)


def download() -> None:
    """Fetch FashionMNIST once in the main process, so parallel workers do not race on the download."""
    import torchvision  # noqa: PLC0415

    torchvision.datasets.FashionMNIST(DATA_DIR, train=True, download=True)


@lru_cache
def load(device: str) -> tuple[torch.Tensor, ...]:
    """Fixed train/validation split of the 60k training images, held in memory on `device`."""
    import torchvision  # noqa: PLC0415

    ds = torchvision.datasets.FashionMNIST(DATA_DIR, train=True, download=False)
    images = ds.data.float().div(255).sub(0.5).div(0.5).unsqueeze(1)
    perm = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
    val, train = perm[:VAL_SIZE], perm[VAL_SIZE : VAL_SIZE + TRAIN_SUBSET]
    return tuple(t.to(device) for t in (images[train], ds.targets[train], images[val], ds.targets[val]))


def to_hparams(x: torch.Tensor) -> tuple[float, float, float]:
    """Map a point of [0,1]^3 to (lr, weight decay, dropout)."""
    z = LOWER + x.double().cpu().clamp(0, 1) * (UPPER - LOWER)
    return 10 ** z[0].item(), 10 ** z[1].item(), z[2].item()


def train_val_loss(x: torch.Tensor, seed: int, device: str) -> float:
    """Train once with `seed` (init, dropout masks, batch order) and return the best validation loss, capped."""
    lr, wd, p = to_hparams(x)
    xtr, ytr, xva, yva = load(device)
    torch.manual_seed(seed)
    model = GarmentClassifier(p).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    order_gen = torch.Generator().manual_seed(seed)
    best = math.inf
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(ytr), generator=order_gen).to(device)
        for i in range(0, len(ytr), BATCH):
            idx = order[i : i + BATCH]
            opt.zero_grad()
            F.cross_entropy(model(xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = sum(
                F.cross_entropy(model(xva[i : i + 2000]), yva[i : i + 2000], reduction="sum").item()
                for i in range(0, len(yva), 2000)
            ) / len(yva)
        if not math.isfinite(vloss):
            return DIVERGED_LOSS
        best = min(best, vloss)
    return min(best, DIVERGED_LOSS)


class HPO:
    """bo_highdim.py problem interface: d, name, known, catch, utility, storm_frac (no closed-form fish or noise)."""

    expensive = True  # bo_highdim.py scores the recommendation only every few rounds

    def __init__(self, risk: float) -> None:
        self.name, self.d, self.k, self.risk, self.device = "hpo", 3, 3, risk, "cpu"
        self.known = torch.empty(0, 3, dtype=torch.double)
        self._scores: dict[tuple[float, ...], float] = {}

    def catch(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        seeds = torch.randint(2**31 - 1, (len(x),), generator=gen).tolist()
        return torch.tensor([-train_val_loss(xi, s, self.device) for xi, s in zip(x, seeds, strict=True)])

    def utility(self, x: torch.Tensor) -> torch.Tensor:
        """Minus the risk-adjusted validation loss over the held-out seeds, memoized (recommendations repeat)."""
        out = []
        for xi in x:
            key = tuple(round(v, 6) for v in xi.tolist())
            if key not in self._scores:
                losses = torch.tensor([train_val_loss(xi, 10**9 + k, self.device) for k in range(EVAL_SEEDS)])
                self._scores[key] = -(losses.mean() + self.risk * losses.std()).item()
            out.append(self._scores[key])
        return torch.tensor(out, dtype=torch.double)

    def storm_frac(self, x: torch.Tensor, y: torch.Tensor) -> float:  # noqa: ARG002
        """Share of casts whose training diverged or ended near guessing level."""
        return (-y >= 0.9 * DIVERGED_LOSS).float().mean().item()
