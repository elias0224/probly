#!/usr/bin/env bash
# Deep-sea oil drilling (bo_highdim.py --problem drill): where to drill in (east, north, target depth).
#   dome:  richest reservoir (expected profit 1.02), but under a salt dome 40% of wells are dry: std 0.98
#   shelf: shallow and reliable (0.67, std 0.18)
#   deep:  reliable but costly to reach (0.88, std 0.27) -> the risk-adjusted optimum (utility 0.62)
# A risk-unaware strategy should drill into the dome; a risk-aware one should find the deep reservoir. The noise is
# hit-or-miss (Bernoulli), not Gaussian, so this also tests the models' Gaussian aleatoric heads.
#
# Same conventions as run_gpu.sh: resumable, RUNS=/abs/path for output outside the repo, WORKERS=n.
# Queued after run_gpu_next.sh by:  tmux new -d -s bodrill 'while tmux has-session -t bonext 2>/dev/null; do sleep 60; done; bash local/bo/run_gpu_drill.sh'
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-local/bo}
WORKERS=${WORKERS:-$(( $(nproc) < 6 ? $(nproc) : 6 ))}
mkdir -p "$RUNS/highdim"
LOG=$RUNS/run_gpu_drill.log
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "===== [$(date '+%F %T')] $* ====="; }

stage "checking CUDA, results -> $RUNS, $WORKERS workers"
uv run --with botorch python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"

stage "1/1 deep-sea oil drilling, d=3"
uv run --with botorch python local/bo/bo_highdim.py --device cuda --workers "$WORKERS" --problem drill \
    --seeds 20 --rounds 60 --alphas 1 2 --betas 2 \
    --models SNGP "SNGP (skip)" "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch qLogNEI" "BoTorch RAHBO" \
    --out "$RUNS/highdim/drill"

stage "all done"
