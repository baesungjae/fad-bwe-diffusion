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
