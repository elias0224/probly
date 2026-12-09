#!/usr/bin/env bash
# Resume the paused BO runs until a deadline, then commit and push the results and shut down (2026-12-09).
#   1. hartmann6 (stage 4/5 of run_gpu_next.sh, was at 105/140)
#   2. deep-sea drilling (run_gpu_drill.sh)
#   3. pond d=10, 150 rounds (stage 5/5 of run_gpu_next.sh), cut off at the deadline if not done
# Stages 1-3 of run_gpu_next.sh are finished. Each stage is resumable; a stage cut off at STOP keeps its finished runs.
# STOP: when computing stops; then plots, git commit + push of the results (force-added, they are gitignored), poweroff.
# Run:   tmux new -d -s bonext 'bash local/bo/run_until_deadline.sh'    Watch: tail -f local/bo/run_until_deadline.log
set -uo pipefail
cd "$(dirname "$0")/../.."
RUNS=local/bo
WORKERS=${WORKERS:-$(( $(nproc) < 6 ? $(nproc) : 6 ))}
STOP=${STOP:-2026-12-09 15:25}
SHUTDOWN=${SHUTDOWN:-1}
LOG=$RUNS/run_until_deadline.log
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "===== [$(date '+%F %T')] $* ====="; }

PY=(uv run --with botorch --with torchvision python local/bo/bo_highdim.py --device cuda --workers "$WORKERS")

# Run one experiment until STOP; if it is cut off, redraw its plots from the finished runs.
run() {
    local out=$1; shift
    local left=$(( $(date -d "$STOP" +%s) - $(date +%s) ))
    if [ "$left" -le 300 ]; then echo "past $STOP, skipping"; return 0; fi
    if ! timeout --signal=INT --kill-after=60 "$left" "${PY[@]}" "$@" --out "$out"; then
        echo "stopped (deadline or error), plotting the finished runs"
        timeout 300 "${PY[@]}" "$@" --out "$out" --plot-only || true
    fi
}

stage "checking CUDA, $WORKERS workers, computing until $STOP"
uv run --with botorch python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"

stage "1/3 hartmann6 (finish stage 4/5)"
run "$RUNS/highdim/next_hartmann6" --problem hartmann6 --seeds 20 --rounds 60 --alphas 1 2 --betas 2 \
    --models SNGP "SNGP (skip)" "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch RAHBO"

stage "2/3 deep-sea oil drilling, d=3"
run "$RUNS/highdim/drill" --problem drill --seeds 20 --rounds 60 --alphas 1 2 --betas 2 \
    --models SNGP "SNGP (skip)" "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch qLogNEI" "BoTorch RAHBO"

stage "3/3 pond d=10, 150 rounds (until $STOP)"
run "$RUNS/highdim/next_pond_d10_r150" --problem pond --dim 10 --seeds 20 --rounds 150 --alphas 2 --betas 2 \
    --models "SNGP (skip)" "MC dropout" DDU --botorch "BoTorch UCB" "BoTorch RAHBO" "BoTorch TuRBO"

stage "commit + push results"
mapfile -t FILES < <(ls -d $RUNS/highdim/next_*/* $RUNS/highdim/drill/* 2>/dev/null)
FILES+=("$RUNS/run_gpu_next.log" "$RUNS/run_until_deadline.log" "$RUNS/run_until_deadline.sh")
uv run prek run --files "${FILES[@]}" || true   # fixes end-of-file/whitespace in text results
git add -f "${FILES[@]}"
git commit -m "Add BO results: next_* stages, drill, pond d=10 at 150 rounds (cut off at $STOP)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push origin bo-gpu-run && touch "$RUNS/PUSHED"

stage "shutdown"
if [ "$SHUTDOWN" = 1 ]; then systemctl poweroff --no-ask-password || sudo -n poweroff || echo "poweroff not permitted"; fi
