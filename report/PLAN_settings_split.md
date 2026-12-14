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

## Outcome (appended 2026-12-14 after both runs; text above unchanged)

Compute: 2x RTX 2080 Ti, 3.0 GPU-h by job wall time (corrected from an earlier estimate of 2.6; sweep 9 runs x 160 outputs, EnCodec embeddings of the 500-clip
runs); split on CPU. Files: `report/baseline_settings.json`, `report/fad_split.json`.

A. Raw LSD (default 1.363; published 0.82). Difference to default with paired t_7 interval, gap closed g:

| Run | LSD | Diff [95% CI] | g |
|---|---|---|---|
| cfg1 | 1.352 | -0.011 [-0.041, +0.020] | 2% |
| cfg2 | 1.350 | -0.013 [-0.029, +0.003] | 2% |
| cfg5 | 1.377 | +0.015 [-0.008, +0.037] | -3% |
| steps100 | 1.355 | -0.007 [-0.015, +0.000] | 1% |
| steps200 | 1.352 | -0.010 [-0.024, +0.003] | 2% |
| eta0 | 1.377 | +0.015 [+0.002, +0.027] | -3% |
| cheby | 1.345 | -0.018 [-0.030, -0.005] | 3% |
| combo (CFG 2, 200 steps, eta 1, cheby1) | 1.338 | -0.025 [-0.036, -0.013] | 5% |

Every run has g < 0.2: settings in this range do not explain the gap (prediction held). The fixed Chebyshev filter
and the combination help measurably but close at most 5% of it.

B. Averaging effect Delta = average - single, FAD-inf terms, t_19 intervals:

| Embedding, CFG | Delta FAD | Delta M (mean) | Delta C (cov) | Delta tr(S_s) |
|---|---|---|---|---|
| CLAP 3.5 | +0.0079 [+0.0036, +0.0122] | +0.0057 [+0.0022, +0.0092] | +0.0021 [+0.0009, +0.0034] | -0.015 [-0.018, -0.012] |
| CLAP 5.0 | -0.0142 [-0.0192, -0.0092] | -0.0110 [-0.0153, -0.0067] | -0.0033 [-0.0042, -0.0023] | -0.013 [-0.016, -0.009] |
| EnCodec 3.5 | +0.056 [-0.124, +0.236] | -0.056 [-0.076, -0.035] | +0.112 [-0.052, +0.276] | -5.4 [-6.0, -4.8] |
| EnCodec 5.0 | -0.486 [-0.770, -0.202] | -0.125 [-0.156, -0.093] | -0.361 [-0.624, -0.099] | -7.5 [-8.5, -6.5] |

S1 supported (CLAP, CFG 5.0, Delta M < 0). S2 supported (CLAP, CFG 3.5, Delta C > 0). But the hypothesis behind them
holds only in part: in CLAP the mean term carries most of the effect at both scales (72% of the loss at 3.5, 77% of the
gain at 5.0), so at 3.5 averaging also moves the outputs away from the reference, not only removes spread. Averaging
shrinks the spread tr(S_s) in every case. In EnCodec the mean term falls at both scales and the covariance term
decides the sign.
