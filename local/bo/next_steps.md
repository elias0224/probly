# Next steps for risk-aware BO (written 2026-12-08)

## State on 2026-12-08
- `run_gpu_next.sh` was stopped during stage 4/5 (hartmann6), with 105/140 runs done. Stages 1-3 (pond d2, lake, hpo) are complete.
- The `bodrill` waiter was stopped too, so the drill stage will not start on its own.
- Resume (from ~/code/probly):
      tmux new -s bonext 'bash local/bo/run_gpu_next.sh'
  Optionally start the drill waiter again afterwards:
      tmux new -d -s bodrill 'while tmux has-session -t bonext 2>/dev/null; do sleep 60; done; bash local/bo/run_gpu_drill.sh; exec bash'

## Results so far (final regret, lower is better)
- pond d2: risk-aware clearly helps. DDU a=2 0.039, SNGP a=1 0.077, RAHBO a=2 0.102; all a=0 settings 0.23-0.34 (random 0.26).
  SNGP (skip) is worse than our SNGP here.
- lake: the BO group's result holds over 20 seeds. SNGP (skip) a=2 0.009; RAHBO a=2 b=1 is best at 0.003; our SNGP is only mid-table (0.13).
- hpo: no signal, everything 0.524-0.547. The mean-regret column is a round-0 artifact (MC dropout/DDU at ~2.1 at round 0).
- hartmann6 (partial): alpha>0 does not help; DDU a=0 0.313 is best; NN surrogates trail the GP strategies.

## Plan, in order
1. Finish stage 5 and the drill.
2. Diagnostic: log the alea_std error against the true `prob.noise_std` (and the epi_std error) every 10 rounds per model.
   Question: does 6D fail because the noise head is bad after ~90 casts? That decides whether the fix is the acquisition or the surrogate.
3. Aleatoric-blind check: `--recommend {risk,mean}` (recommend argmax(mean), optionally MSE-trained heads), plus a regret column on plain f.
   Note: the alpha=0 rows already explore with epistemic uncertainty only, but they still recommend argmax(mean - RISK*alea_std) (bo_highdim.py:653).
4. Alpha ramp: alpha goes from 0 to RISK over the run (explore on epistemic first, avoid risk once the noise head is trained).
   Prior work: entropy->BALD blending in active learning (arXiv 2607.09831); EI->PI switching (Benjamins et al.).
5. Optimistic noise, the real RAHBO: penalize alea_std - gamma*spread(alea) (spread from ensemble/MC samples/SNGP).
   Our "BoTorch RAHBO" (bo_highdim.py:544) uses the point noise estimate, a simplification of Makarova et al. 2021, who use an LCB on the variance.
6. IDS-style acquisition (Kirschner & Krause, COLT 2018): aleatoric uncertainty as the cost of information, separate from risk:
   mean - a*alea_std + b*sqrt(log(1 + epi^2/alea^2)).
7. Bandit portfolio (GP-Hedge, Hoffman et al.; discounted bandit, PDBO 2024) over {a=0, a=1, a=2, IDS, TS}.
   Do this after 4/5: the hedge reward is only as good as the noise head.
8. Only if the drill shows the Gaussian heads failing: quantile/CVaR target (Picheny, Moss et al., UAI 2022), quantile head for the NNs.
9. In 6D, the surrogate is probably the bottleneck: TuRBO trust regions with our models; pretrained surrogates (GIT-BO arXiv 2505.20685,
   Decoupled PFNs arXiv 2605.06413, which claims an identifiable epistemic/aleatoric split; seen only as an abstract).
- Drop HPO from the comparison or make it harder: it cannot separate the methods.
- The 2026 arXiv refs were seen only as search snippets: check them before citing.

## Sources
- RAHBO: https://arxiv.org/abs/2111.03637
- IDS heteroscedastic: https://proceedings.mlr.press/v75/kirschner18a.html
- GP-Hedge: https://www.cs.ubc.ca/~nando/papers/uaiBayesOpt.pdf
- PDBO: https://arxiv.org/pdf/2406.08799
- Bandit/LLM acquisition switching: https://arxiv.org/html/2609.19550, https://arxiv.org/pdf/2602.07904
- Aggregated AL acquisitions: https://www.arxiv.org/pdf/2602.07440
- Entropy->BALD: https://arxiv.org/pdf/2607.09831
- Acquisition switching: https://arxiv.org/pdf/2305.08624
- Quantile BO: https://proceedings.mlr.press/v180/picheny22a/picheny22a.pdf
- BNN surrogates for BO: https://arxiv.org/pdf/2305.20028
- ERAHBO: https://arxiv.org/abs/2607.26680
- GIT-BO: https://arxiv.org/pdf/2505.20685
- Decoupled PFNs: https://arxiv.org/pdf/2605.06413
