# Plan: inference settings behind the baseline gap, and the FAD mean/covariance split

Written and committed before either analysis is run (2026-12-14). Results will be appended under "Outcome" without
editing this text.

## A. Baseline check: do inference settings explain the LSD gap?

Under the published protocol (80 NVSR test-speaker files, two input low-pass filters, `ssr_eval` LSD of the raw output)
the public `speech` checkpoint scores 1.35-1.37 against the published 0.82. The paper does not state its DDIM steps,
CFG scale or eta, and it pre-filters evaluation inputs with an order-8 Chebyshev filter, whereas the released library
draws the condition filter type at random (butter, cheby1, ellip, bessel) after seeding.

Runs (`stage7/src/stage7_paper_protocol.py --samples 1`, speech checkpoint, same files and seeds as before), each
changing one setting from the default (CFG 3.5, DDIM 50, eta 1, library-random filter):

| Run | Change |
|---|---|
| default | none (rerun on the same GPUs as the others) |
| cfg1, cfg2, cfg5 | CFG 1.0, 2.0, 5.0 |
| steps100, steps200 | DDIM 100, 200 steps |
| eta0 | eta 0 (deterministic DDIM) |
| cheby | condition filter fixed to cheby1 (the paper's evaluation filter type) |
| combo | the best value of each setting above together (`report/baseline_settings.py combo`); skipped if it equals a run above |

Score per run: LSD averaged per speaker, over the 8 speakers, then over the two input filters. Gap closed
g = (LSD_default - LSD_run) / (LSD_default - 0.82). Differences to the default are paired by speaker (t_7 interval).

Decision rule:
- some run (including combo) has g >= 0.5: inference settings are a material cause of the gap; report the setting.
- every run has g < 0.2: settings in this range do not explain the gap; released weights (or training) remain the
  likelier cause, still untested.
- otherwise: settings explain part of the gap.

Prediction: no run reaches g >= 0.5.

## B. Which FAD term carries the averaging effect?

FAD = M + C, with mean term M = |mu_s - mu_r|^2 and covariance term C = tr(S_s) + tr(S_r) - 2 tr((S_s S_r)^1/2).
`report/fad_split.py` extrapolates both terms with the same 1/n fit as FAD-inf (so M_inf + C_inf = FAD_inf) on the
500-clip embeddings (`runs/stage7_g50main/fadin`, sample 0 and the 8-sample average, CFG 3.5 and 5.0), with paired
leave-one-speaker-out intervals (t_19). Delta_X = X(average) - X(single).

Hypothesis (the account behind the report's Result 4): at CFG 5.0 single samples sit off the reference distribution and
averaging moves them back toward it; at CFG 3.5 they sit inside it and averaging mainly removes variability.

Predictions (supported if the 95% t_19 interval excludes zero in the predicted direction):
- S1 (CLAP, CFG 5.0): Delta_M < 0.
- S2 (CLAP, CFG 3.5): Delta_C > 0.

EnCodec and the spread term tr(S_s) are reported as exploratory, without predictions.
