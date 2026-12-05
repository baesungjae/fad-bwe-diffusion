# Plan for Result 4 (precision and recall of sample averaging), recorded 2026-12-05 before the run

Status when recorded: precision and recall (k = 3, CLAP frame embeddings, references as the real set) are known from
the development run for the 150-clip CFG sweep and for 500 clips at CFG 3.5 (`report/clap_pr.json`). They are not
known for 500 clips at CFG 5.0. The final-run audio and embeddings were deleted, so both 500-clip runs (CFG 3.5 and
5.0; `stage7/configs/stage7_g50main.json`, same seeds) are regenerated and re-embedded. The CFG 3.5 samples repeat
the development draws (same seeds), so only the CFG 5.0 values are new.

Quantities (500 clips, 20 speakers): for the single sample (sample 0) and the 8-sample waveform average, precision
P and recall R; the averaging changes dP = P(avg) - P(single) and dR = R(avg) - R(single); the seed-to-seed
changes P(sample 1) - P(sample 0) and R(sample 1) - R(sample 0). Intervals: paired 95% leave-one-speaker-out
jackknife (the same speaker removed from the reference and from every system), as for FAD in the report.

Predictions, each judged by whether its interval excludes zero in the stated direction:
- P1 (CFG 5.0, new): averaging raises precision, dP > 0.
- P2 (CFG 5.0, new): single-sample precision is lower at CFG 5.0 than at 3.5.
- P3 (CFG 3.5, development values seen): averaging lowers recall, dR < 0.
A prediction whose interval contains zero is reported as not supported; none is dropped from the report.
The seed-to-seed changes are reported next to each averaging change as its scale.

## Outcome (added 2026-12-05 after the run; the plan above is unchanged)

`report/clap_pr_jk.json`, printed by `python report/make_tables.py` (section "Result 4"):
- P1 supported: dP at CFG 5.0 = +0.090 [+0.064, +0.115].
- P2 supported: single-sample precision CFG 5.0 - 3.5 = -0.089 [-0.115, -0.064] (0.866 vs 0.955).
- P3 supported: dR at CFG 3.5 = -0.017 [-0.034, -0.001].
Seed-to-seed changes are at most 0.006 in absolute value, and all their intervals contain zero. The CFG 3.5 values repeat the
development run (+0.018, -0.017). Not predicted: averaging also raises recall at CFG 5.0, +0.042 [+0.023, +0.062].

Note (added with the report restructure): the report now uses t19 intervals everywhere. Under t19, P3 is -0.017 [-0.035, +0.001] and is reported as not supported; the z = 1.96 verdict above is kept as originally recorded.
