# Plan for Result 4 in EnCodec (precision and recall of sample averaging), recorded 2026-12-05 before the run

Status when recorded: Result 4 (`report/PLAN_result4.md`, `report/clap_pr_jk.json`) measured precision and recall
only in CLAP. EnCodec precision and recall of the regenerated 500-clip runs (CFG 3.5 and 5.0, same audio as Result 4)
have not been computed; the EnCodec embeddings of these files do not exist yet. Known EnCodec values from the report:
the FAD-infinity averaging contrast is -0.49 [-0.75, -0.22] at CFG 5.0 and +0.06 [-0.11, +0.22] at CFG 3.5.

Question: does the precision/recall account of Result 4 hold in a second embedding (L19 pitfall iii)?

Method: identical to Result 4 (k = 3, references as the real set, paired 95% leave-one-speaker-out jackknife over the
20 speakers, decision by whether the interval excludes zero in the stated direction), with
`--embedding encodec-emb-48k --stride 150`. EnCodec gives 150 frames per second; every 150th frame (offset 75) is
kept so the frame pool has about the density of CLAP (one frame per second, 2,500 frames per system). Per-clip means
use all frames and are reported as well.

Predictions (frame pool):
- E1 (CFG 5.0): averaging raises precision, dP > 0.
- E2 (CFG 5.0): single-sample precision is lower at CFG 5.0 than at 3.5.
- E3 (CFG 3.5): averaging lowers recall, dR < 0.
E3 is the weakest: EnCodec's FAD-infinity contrast at CFG 3.5 is near zero, so "precision and recall move with
FAD-infinity" would expect no recall loss there, while the CLAP pattern expects one. Either outcome is reported.
A prediction whose interval contains zero is reported as not supported; none is dropped.

## Outcome (added 2026-12-05 after the run; the plan above is unchanged)

`report/encodec_pr_jk.json`, printed by `python report/make_tables.py` (section "Result 4 ... EnCodec"):
- E1 supported: dP at CFG 5.0 = +0.040 [+0.016, +0.064].
- E2 supported: single-sample precision CFG 5.0 - 3.5 = -0.036 [-0.056, -0.017] (0.883 vs 0.920).
- E3 not supported: dR at CFG 3.5 = +0.010 [-0.030, +0.050]. This matches EnCodec's null FAD-infinity contrast at
  CFG 3.5, not the CLAP pattern.
Not predicted: at CFG 3.5 averaging raises EnCodec precision, +0.021 [+0.003, +0.038]; at CFG 5.0 the recall change
is -0.020 [-0.052, +0.011] (CLAP: +0.042). EnCodec recall is noisier: its seed-to-seed intervals reach +-0.07.
