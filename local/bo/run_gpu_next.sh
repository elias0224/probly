#!/usr/bin/env bash
# Next steps after the fair-UCB run (run_gpu.sh, finished 2026-12-03), compared against the BO group's results
# (janniscx/probly: posterior-model-acqf for SNGP, hyperparameter-tuning for FashionMNIST HPO).
#
#   1/5 pond d=2 again: the old d=2 layout merged schools A and B inside the storm (no calm optimum), now fixed.
#   2/5 the group's fishing lake, 20 seeds: does their single-seed SNGP result (regret 0.001) hold up?
#   3/5 risk-aware hyperparameter tuning (their CNN, training seed = noise): a real problem with divergence risk.
#   4/5 hartmann6: add "SNGP (skip)" and alpha=1 (= the true risk weight) to the existing 20-seed runs.
#   5/5 pond d=10 with 150 rounds, the budget the predictions were written for; at 60 rounds nothing found a school.
#
# beta=1 vs 2 in stages 1-2: the group's best setting was sqrt(beta)=1 on the epistemic std with lambda=2, i.e.
# our beta=1, alpha=2; our runs used beta=2. "SNGP (skip)" is their SNGP recipe, "SNGP" ours, side by side.
#
# Same conventions as run_gpu.sh: resumable (rerun after a crash, finished runs are skipped), RUNS=/abs/path for
# output outside the repo, WORKERS=n (default min(cores, 6)).
# Run:   tmux new -s bonext 'bash local/bo/run_gpu_next.sh'      Watch: tail -f $RUNS/run_gpu_next.log
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-local/bo}
WORKERS=${WORKERS:-$(( $(nproc) < 6 ? $(nproc) : 6 ))}
mkdir -p "$RUNS/highdim"
LOG=$RUNS/run_gpu_next.log
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "===== [$(date '+%F %T')] $* ====="; }

stage "checking CUDA, results -> $RUNS, $WORKERS workers, $(nproc) CPU cores"
uv run --with botorch python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"

PY=(uv run --with botorch --with torchvision python local/bo/bo_highdim.py --device cuda --workers "$WORKERS")
NN=(SNGP "SNGP (skip)" "MC dropout" DDU)

stage "1/5 pond d=2, fixed layout"
"${PY[@]}" --problem pond --dim 2 --seeds 20 --rounds 60 --alphas 1 2 --betas 1 2 \
    --models "${NN[@]}" --botorch "BoTorch UCB" "BoTorch RAHBO" --out "$RUNS/highdim/next_pond_d2"

stage "2/5 the BO group's lake"
"${PY[@]}" --problem lake --seeds 20 --rounds 30 --alphas 1 2 --betas 1 2 \
    --models "${NN[@]}" --botorch "BoTorch UCB" "BoTorch RAHBO" --out "$RUNS/highdim/next_lake"

stage "3/5 risk-aware hyperparameter tuning (FashionMNIST CNN)"
"${PY[@]}" --problem hpo --seeds 10 --rounds 40 --alphas 1 2 --betas 2 \
    --models "${NN[@]}" --botorch "BoTorch UCB" "BoTorch qLogNEI" "BoTorch RAHBO" --out "$RUNS/highdim/next_hpo"

stage "4/5 hartmann6, + SNGP (skip) and alpha=1 (reuses the 20 seeds of fair_ucb_hartmann6)"
if [ ! -e "$RUNS/highdim/next_hartmann6/runs.jsonl" ] && [ -e "$RUNS/highdim/fair_ucb_hartmann6/runs.jsonl" ]; then
    mkdir -p "$RUNS/highdim/next_hartmann6"
    cp "$RUNS/highdim/fair_ucb_hartmann6/runs.jsonl" "$RUNS/highdim/next_hartmann6/"
fi
"${PY[@]}" --problem hartmann6 --seeds 20 --rounds 60 --alphas 1 2 --betas 2 \
    --models "${NN[@]}" --botorch "BoTorch UCB" "BoTorch RAHBO" --out "$RUNS/highdim/next_hartmann6"

stage "5/5 pond d=10, 150 rounds (longest stage, last)"
"${PY[@]}" --problem pond --dim 10 --seeds 20 --rounds 150 --alphas 2 --betas 2 \
    --models "SNGP (skip)" "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch RAHBO" "BoTorch TuRBO" \
    --out "$RUNS/highdim/next_pond_d10_r150"

stage "all done"
