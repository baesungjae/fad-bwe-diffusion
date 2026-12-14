# Plan: add-back control for the CLAP reversal

Written and committed before the add-back audio is built or embedded (2026-12-14). Results will be appended under
"Outcome" without editing this text.

## Question

Result 3 showed that scaling a single sample's band above 8 kHz to the average's energy does not reproduce the
average in CLAP (share 27% at CFG 3.5, -31% at 5.0). Averaging changes more than level: it keeps the part the 8
samples share and shrinks the sample-specific part d = s0 - mean8. Does CLAP FAD-inf respond to *how much*
sample-specific energy is kept, or to *what* that part contains?

## Hypothesis

H (amount): CLAP FAD-inf depends on the amount of sample-specific energy kept on top of the shared part, with a best
amount set by the reference. At CFG 3.5 single samples carry about that amount; at CFG 5.0, where the single-sample
high band is ~5 dB too loud, they carry too much. If so, replacing d by a copy with the same STFT magnitude and random
phase (new content, same amount) acts like d itself.

## Arms (`stage7/src/stage7_addback.py`, from `runs/stage7_g50main/fadin`, 500 clips, CFG 3.5 and 5.0)

- a25, a50, a75: mean8 + alpha (s0 - mean8), alpha = 0.25, 0.5, 0.75 (alpha 0 = average, 1 = single sample).
- pn: mean8 + n, n with the STFT magnitude of d (2048-point frames, hop 512), uniform random phase, rescaled per clip to
  the energy of d.

CLAP and EnCodec embeddings (fadtk, as before); FAD-inf, the mean/covariance split and paired leave-one-speaker-out t_19
intervals by `report/addback.py` with the same random states as `report/fad_split.py`, so single and average reproduce
`report/fad_split.json`.

## Predictions (CLAP; "supported" if the 95% t_19 interval excludes zero in the predicted direction)

- B1 (CFG 5.0): FAD-inf(pn) - FAD-inf(mean8) > 0.
- B2 (CFG 3.5): FAD-inf(pn) - FAD-inf(mean8) < 0.
- B3 (both scales, point estimates): pn lies closer to the single sample than to the average,
  |FAD-inf(pn) - FAD-inf(s0)| < |FAD-inf(mean8) - FAD-inf(s0)|.
- B4 (point estimates): the alpha in {0, 0.25, 0.5, 0.75, 1} with the lowest FAD-inf is larger at CFG 3.5 than at 5.0.

Reading: B1-B3 supported means the phase-random copy acts like d, so the amount of sample-specific energy, not its
content, drives the CLAP preference (H). B1 or B2 failing in the opposite direction, or pn sitting next to the average,
means what d contains matters, and H is rejected. B4 alone does not separate H from "averaging is simply better at 5.0".
EnCodec and the alpha curve beyond B4 are reported as exploratory, without predictions.

## Outcome (appended 2026-12-14 after the run; text above unchanged)

Compute: one RTX 2080 Ti, about 0.4 GPU-h (building the arms, CLAP and EnCodec embeddings); FAD-inf on CPU.
File: `report/addback.json`. Single and average reproduce `report/fad_split.json`.

CLAP FAD-inf (500 clips):

| CFG | single (alpha 1) | a75 | a50 | a25 | average (alpha 0) | pn |
|---|---|---|---|---|---|---|
| 3.5 | 0.0144 | 0.0133 | 0.0154 | 0.0196 | 0.0223 | 0.0435 |
| 5.0 | 0.0328 | 0.0252 | 0.0198 | 0.0182 | 0.0185 | 0.0583 |

- B1 (CFG 5.0, pn - average > 0): +0.0398 [+0.0317, +0.0478]. Supported.
- B2 (CFG 3.5, pn - average < 0): +0.0212 [+0.0125, +0.0300]. Failed, opposite direction.
- B3 (pn closer to single than average): failed at both scales; pn is worse than both (pn - single +0.0291 at 3.5,
  +0.0255 at 5.0).
- B4 (best alpha larger at 3.5 than at 5.0): supported (0.75 vs 0.25).

H (amount) is rejected: the phase-random copy does not act like d. Exploratory: the alpha curve has an interior minimum
at both scales (CFG 3.5: a75 - single -0.0011 [-0.0024, +0.0002]; CFG 5.0: a25 - average -0.0003 [-0.0011, +0.0004]),
and EnCodec gives the same best alphas (0.75, 0.25) and the same pn ordering.

Quality check: d carries a median 42% (CFG 3.5) and 52% (5.0) of its energy below 8 kHz, so pn also adds phase-random
noise below 8 kHz. B2/B3 therefore cannot separate "the content of the high-band part matters" from "noise added in
the speech band hurts". Clipped files per arm: 7-13 of 500.

## Addendum (written after the outcome above, before the follow-up is built): high-band-only control

Post hoc, no prediction. Arm pnh (`stage7_addback.py --hb-only`): average + d below 8 kHz unchanged + random-phase d
above 8 kHz with matched energy. If pnh sits near the single sample, the pn penalty came from the speech-band noise and
the high-band part acts through its amount; if pnh is as bad as pn, its content matters.
