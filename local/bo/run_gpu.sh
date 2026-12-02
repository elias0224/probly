#!/usr/bin/env bash
# Fair test on a headless Ubuntu CUDA box: risk-aware UCB (alpha=2, beta=2) with SNGP / MC dropout / DDU vs BoTorch UCB
# (risk-unaware) and BoTorch RAHBO (risk-aware hetero GP), all beta=2 and the same optimize_acqf; alpha=0 is the paired
# baseline. Resumable: rerun after a crash or reboot, finished runs are skipped.
#
# Setup (once, on the box):
#   git clone -b bo-gpu-run https://github.com/elias0224/probly && cd probly
#   curl -LsSf https://astral.sh/uv/install.sh | sh && uv sync
# Update later: git pull (results are untracked, they stay)
# Run:           tmux new -s bo 'bash local/bo/run_gpu.sh'     (detach Ctrl-b d, reattach: tmux a -t bo)
# Results:       RUNS=/abs/path/to/runs/bo bash local/bo/run_gpu.sh   puts all output outside the repo (default: local/bo)
# Watch:         tail -f $RUNS/run_gpu.log                      (works from a second ssh session too)
# Workers:       WORKERS=8 bash local/bo/run_gpu.sh  (default min(cores, 6); watch nvidia-smi before raising it)
# Progress:      a line every 10 BO rounds per run, one per finished run (with ETA), "still running" every 5 min.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-local/bo}
WORKERS=${WORKERS:-$(( $(nproc) < 6 ? $(nproc) : 6 ))}  # one per CPU core, at most 6 (8 GB GPU)
mkdir -p "$RUNS"
LOG=$RUNS/run_gpu.log
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "===== [$(date '+%F %T')] $* ====="; }

stage "checking CUDA, results -> $RUNS, $WORKERS workers, $(nproc) CPU cores"
uv run --with botorch python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv

HD=(uv run --with botorch python local/bo/bo_highdim.py --device cuda --workers $WORKERS --seeds 20 --rounds 60 --alphas 2 --betas 2
    --models SNGP "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch RAHBO")
stage "1/4 pond d=2";      "${HD[@]}" --problem pond --dim 2  --out $RUNS/highdim/fair_ucb_d2_gpu
stage "2/4 pond d=10";     "${HD[@]}" --problem pond --dim 10 --out $RUNS/highdim/fair_ucb_d10
stage "3/4 hartmann6";     "${HD[@]}" --problem hartmann6     --out $RUNS/highdim/fair_ucb_hartmann6
stage "4/4 grid pond, stormy + calm (GP homo at alpha=0 = plain UCB)"
uv run --with botorch python local/bo/bo_methods.py --device cuda --workers $WORKERS --seeds 20 --rounds 40 --alphas 2 --betas 2 \
    --models "GP (homo)" SNGP "MC dropout" DDU --out $RUNS/results_gpu
stage "all done"
