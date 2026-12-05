# Plan for the held-out test (Result 5), recorded 2026-12-05 before any of these runs

Why: graders noted that (a) every prediction so far was made after a related result was seen, (b) the 20 evaluation
speakers (p260-p279) may be in AudioSR's training data, (c) CFG 5.0 has no 500-clip distortion score and its
spread-skill ratio comes from 6 speakers, and (d) the baseline LSD gap is located but not explained. Nothing below
has been generated or scored when this file is committed.

## Runs
1. **Held-out speakers.** The 8 NVSR/AudioSR test speakers of VCTK 0.92 (p360 p361 p362 p363 p364 p374 p376 s5),
   25 clips each, selected by `data/prepare_vctk_heldout.py` with the same rule as the main set (mic1, 2.5-8 s,
   first by name). Config `stage7/configs/stage7_heldout.json`: the main protocol unchanged (AudioSR speech, DDIM 50,
   eta 1, K = 8 samples, CFG 3.5 and 5.0, first 5 s, gain fit 0.1-7.5 kHz), 200 clips.
2. **500-clip CFG 5.0 scoring** of the existing regenerated Result 4 audio: LSD (`report/lsd_jk.py`) and the
   spread-skill ratio above 8 kHz (`stage7_posterior.py`, then `report/spread_skill_jk.py`).
3. **Baseline, basic checkpoint.** The published-protocol check (80 clips, 2 low-pass filters, 2 seeds) with
   `--model basic` (paper Table 1, VCTK 8 kHz cutoff: AudioSR 1.11, AudioSR-Speech 0.82).

## Statistics
Intervals are paired 95% leave-one-speaker-out jackknife intervals with the t quantile on (speakers - 1) degrees of
freedom (t7 = 2.36 for the 8 held-out speakers, t19 = 2.09 for 20 speakers). A prediction is supported only if its
interval excludes zero in the stated direction; otherwise it is reported as not supported. None is dropped.

## Predictions (held-out speakers)
- H1: at CFG 5.0, averaging lowers CLAP FAD-infinity (mean8 - s0 < 0).
- H2: at CFG 3.5, averaging raises CLAP FAD-infinity (mean8 - s0 > 0). (Weakest: 8 speakers, and the 6-speaker
  sweep's CFG 3.5 interval included zero.)
- H3: at CFG 5.0, averaging raises CLAP frame precision (k = 3).
- H4: single-sample CLAP precision is lower at CFG 5.0 than at 3.5.
- H5: at CFG 5.0, averaging raises EnCodec frame precision (every 150th frame).
- H6: averaging lowers LSD at CFG 3.5 and at 5.0 (two tests).

## Predictions (500 clips, CFG 5.0)
- H7: averaging lowers LSD at CFG 5.0.
- The spread-skill ratio above 8 kHz is reported with its interval; no direction is predicted.

## Decision rule (baseline, basic checkpoint)
Raw LSD averaged over filters and seeds: at most 1.21 (within 0.10 of 1.11) means the gap is specific to the speech
checkpoint; at least 1.50 means a cause shared by both checkpoints (release or protocol); in between is reported as
inconclusive.
