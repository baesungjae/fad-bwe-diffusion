# Supplement to the report

The four-page report keeps one question and one line of evidence. This file holds the secondary analyses and the
details the report points to. Every number here is printed by `python report/make_tables.py` (section names in
brackets) or `python report/share_ci.py`. All intervals are paired leave-one-speaker-out jackknife 95% intervals with
the t quantile on (speakers - 1) degrees of freedom: t19 for the 20 main speakers, t7 for the 8 held-out speakers,
t5 for the 6-speaker sweep (descriptive).

## S1. Energy-swap control [Supplement S1; share_ci.py]

Question: averaging removes high-band energy (single samples sit +5.2 dB above the reference above 8 kHz at CFG 5.0,
and averaging lowers that by 3.6-4.0 dB). Does band energy alone explain the averaging effect on FAD-infinity?

Method. All four "arms" pass through a gain-1 STFT round trip (so the comparison is not confounded by the round trip
itself): unscaled single, unscaled average, single rescaled above 8 kHz to the average's energy (one scalar gain per
clip), and average rescaled to the single's energy. Delta_rt = FAD(average) - FAD(single) after the round trip.
Share = (FAD(rescaled single) - FAD(unscaled single)) / Delta_rt: 100% if energy alone reproduces Delta_rt, negative if
it works against averaging. A band-wise variant uses one gain per 1 kHz band above 8 kHz. Achieved high-band error is
at most 0.114 dB and the low band changes by less than 0.01 dB (quality checks in make_tables).

CLAP FAD-infinity of the four arms:

| Clips | CFG | Single (orig) | Avg (rescaled) | Single (rescaled) | Avg (orig) | Share CLAP | Share EnCodec |
|---|---|---|---|---|---|---|---|
| 150 | 1.0 | 0.0163 | 0.0271 | 0.0206 | 0.0321 | 27% | 58% |
| 150 | 2.0 | 0.0181 | 0.0285 | 0.0213 | 0.0330 | 22% | 51% |
| 150 | 3.5 | 0.0218 | 0.0255 | 0.0243 | 0.0277 | (42%) | - |
| 150 | 5.0 | 0.0413 | 0.0249 | 0.0448 | 0.0249 | -22% | (83%) |
| 500 | 3.5 | 0.0145 | 0.0210 | 0.0166 | 0.0223 | 27% | - |
| 500 | 5.0 | 0.0329 | 0.0196 | 0.0373 | 0.0185 | -31% | 67% |

Parentheses: the Delta_rt interval contains zero, so the share is not interpretable. "-": Delta_rt too small.

500-clip shares with intervals (post hoc): CLAP 27% [5, 49] at CFG 3.5 and -31% [-39, -23] at CFG 5.0 (band-wise
30% [9, 51] and -28% [-36, -19]); EnCodec 67% [45, 89] at CFG 5.0 (band-wise 80% [61, 99]).

Reading. In CLAP, energy accounts for about a quarter of the effect at CFG 3.5 and works against averaging at 5.0, so
scalar or 1 kHz-band energy does not explain the CFG 5.0 reversal. In EnCodec at 5.0 it accounts for most of it. The
control matches band energy only, not spectral or temporal envelope shape. One oddity is not explained: at CFG 5.0,
lowering the single sample's excess energy makes its CLAP FAD-infinity worse (0.0329 to 0.0373).

The recorded decision rule. `prereg/PLAN.md` asked whether each within-pair interval lies inside [-T, T], where T is
the 8-seed standard deviation of single-sample FAD-infinity (0.0002-0.0007 in CLAP). T is 15-25 times smaller than the
speaker half-widths (about 0.004), so the rule could reject but never return "equivalent"; every 500-clip CLAP
interval lies outside [-T, T]. The rule is dated in the text only (the repository was created afterwards). The shares
above are the post-hoc replacement.

## S2. High-band calibration [Supplement S2]

Above 8 kHz, sample-reference waveform correlation is |rho_s0| <= 0.001 at every CFG scale, while sample-sample
correlation is rho_ss = 0.32-0.39. Exact posterior draws satisfy rho_s0 = rho_ss in expectation and a spread-skill ratio
(across-sample variance over K-corrected MSE of the mean) of 1 (Lecture 16, Prop. 3.1).

| CFG | spread-skill | rho_s0 | rho_ss | high-band level vs reference |
|---|---|---|---|---|
| 1.0 (150 clips) | 0.32 | 0.001 | 0.34 | -2.4 dB |
| 2.0 (150) | 0.44 | 0.000 | 0.39 | +0.0 dB |
| 3.5 (150) | 0.63 | -0.001 | 0.38 | +2.3 dB |
| 5.0 (150) | 1.09 | -0.000 | 0.32 | +5.2 dB |
| 3.5 (500) | 0.55 [0.27, 0.83] | -0.000 | 0.38 | +1.3 dB |
| 5.0 (500) | 0.92 [0.52, 1.33] | | | |

The correlation test fails at every scale: samples share a high-band component that the reference does not have.
The spread-skill ratio at CFG 5.0 includes 1; whether that reflects calibration or the excess energy inflating spread
was not tested. Two caveats: the seed also picks AudioSR's random input low-pass filter, so the 8 samples are drawn
under 8 nearby conditions, not one; and the 3.6-4.0 dB drop from averaging is about what averaging 8 signals with
pairwise correlation 0.35 predicts (10 log10((1 + 7 x 0.35)/8) = -3.6 dB).

## S3. CFG sweep and operating point [Report Result 1; Embedding checks]

150 clips, 6 speakers. LSD single -> 8-sample average: 0.531 -> 0.509 (CFG 1.0) ... 0.587 -> 0.543 (CFG 5.0). CLAP
Delta is positive at CFG 1.0-2.0, its interval includes zero at 3.5, and it is negative at 5.0. The average at CFG 5.0
repairs a degraded operating point rather than beating the best single sample: CLAP FAD-infinity of the CFG 1.0 single
sample is 0.0166 +- 0.0005 (8 seeds) against 0.0249 for the CFG 5.0 average (EnCodec goes the other way, 0.879 vs
0.673). Distortion metrics other than LSD (SI-SDR, PESQ-WB, CDPAM) were computed at CFG 3.5 on 500 clips only.

## S4. Baseline check details

Published protocol reconstructed from the paper and its `ssr_eval` LSD: 80 clips (NVSR test speakers p360-p376 and s5,
first 10 mic1 files each), two low-pass filters (STFT, Chebyshev), two seeds. GT-Mel anchor 0.642 (paper 0.64);
0.728 without low-band replacement. Speech checkpoint 1.35-1.37 raw, 1.27-1.28 with the low band replaced; level,
alignment and silent frames change it by less than 0.05; above 8 kHz alone 1.55-1.57 (`report/baseline_gap.json`).
Basic checkpoint 1.528 (STFT filter) and 1.508 (Chebyshev), mean 1.518 against the paper's 1.11
(`report/paper_protocol_basic.json`); the pre-committed rule (`report/PLAN_heldout.md`) put the shared-cause threshold
at 1.50. The two checkpoints keep the paper's order (speech below basic). Not tested: other inference settings (steps,
CFG, eta) and the paper's full test set.

## S5. Listening pilot (anecdotal)

The author alone, not blind to the hypothesis, compared single sample and 8-sample average (`listening/analyze.py`):
the single sample was preferred in 9 of 10 decided trials at CFG 3.5 (matching CLAP FAD-infinity) and in 3 of 3 decided
trials (9 ties) at CFG 5.0 (against FAD-infinity). No perceptual claim is made in the report.

## S6. Statistics notes

The analysis scripts first printed normal-quantile (z = 1.96) intervals; the report and `make_tables.py` now use the t
quantile everywhere. The only conclusion this changes is P3 (CLAP recall at CFG 3.5, -0.017 [-0.035, +0.001]), which
is therefore reported as not supported. No multiplicity correction is applied to the exploratory cells.

## Note on commit history
The public mirror was created after development, so `report/PLAN_result4.md` and `report/PLAN_result4_encodec.md` appear there in the same commits as their results; their recorded order (plan f9b1e6d at 06:44 before results cfeadda at 10:56; plan 9eaf800 at 12:01 before results 0dd8cc4 at 13:45, all 2026-12-05 KST) is in the development repository. `report/PLAN_heldout.md` was pushed to the public mirror before generation (643d03c, 14:53) and its results afterwards (17051d5, 17:46).
