# Bets before the high-dim run (2026-11-26)

Final regret, best alpha per strategy, 20 seeds x 150 rounds. Regret levels to read the results against:

| outcome | pond d10 | hartmann6 |
|---|---|---|
| found the risk-adjusted optimum | ~0 | ~0 |
| sits on the rich/stormy mode (B / x*) | 0.27 | 0.38 |
| sits on school C | 0.41 | - |
| found nothing | ~0.95 | - |

## pond d10
1. BoTorch RAHBO, alpha=1 (~0.15)
2. GP (hetero), alpha=1 (~0.2)
3. BoTorch hetero qLogNEI (~0.25)
4. BoTorch TuRBO (~0.27)
5. SNGP, alpha=1 (~0.3)
6. BoTorch qLogNEI (~0.3)
7. BoTorch UCB (~0.3)
8. GP (homo) (~0.35)
9. Deep ensemble, alpha=2 (~0.5)
10. MC dropout, alpha=2 (~0.6)
11. Random casts (~0.95)

## hartmann6
1. BoTorch RAHBO, alpha=1 (~0.1)
2. GP (hetero), alpha=1 (~0.15)
3. BoTorch hetero qLogNEI (~0.3)
4. BoTorch TuRBO / qLogNEI / UCB, tied (~0.38)
5. GP (homo) (~0.4)
6. SNGP, alpha=1 (~0.45)
7. Deep ensemble (~0.6)
8. MC dropout (~0.7)
9. Random casts

## Side bets
- A: In both problems the GP-based strategies beat the probly NN models (SNGP, deep ensemble, MC dropout) on final regret; SNGP is the best of the probly models.
- B: The risk-unaware strategies end up close to the regret of the rich mode (0.27 / 0.38). Their seed-to-seed spread is small on hartmann6, where they reliably find x*.
- C: In 10D the gain from alpha is smaller than in 2D. In pond d10, finding any school at all matters more than which one.
- D: alpha=1 is best for the GP-based strategies; alpha=2 is best for the deep ensemble and MC dropout, which learn too little noise.
- E: BoTorch UCB beats GP (homo), so gradient search beats our candidate set, but only slightly.
- F: TuRBO is the best risk-unaware strategy in pond d10.
