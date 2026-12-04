# Final run on one RTX 5090 (batched FP32): the results used in the report

`stage7_local_5090b/` repeats every GPU step of the report on one RTX 5090 with the seed-preserving batched sampler of
`stage7_generate.py` (`audiosr.sampler = "own"`, `batch_size = 8`, FP32; DDIM 50, η = 1, same seeds, configurations
and protocol). FlashSR, MossFormer2-SR and VGGish are not rerun (not used in the report). Scoring was split into clip
shards (`stage7_score.py --shard i/n`, then `merge`), which gives the same `scores.jsonl` as one process.

Measured GPU time: generation of 11,600 samples plus the 320-sample published-protocol check 2.92 h (0.82–0.90 s per
sample, peak allocation 22.6 GiB), CLAP and EnCodec embeddings 0.88 h: about 3.8 GPU-hours in total.

Against `stage7_local/` (GTX 1080 Ti, one sample per call), every decision of the level-matched control and of the
band-wise check is unchanged; reported FAD∞ values differ by at most 0.0003 and the shares by at most 2 percentage
points (e.g. sweep 21–40% → 22–42%, band-wise 31% → 30% at CFG 3.5). Against the unbatched RTX 5090 rerun
(`stage7_local_5090/`) the printed numbers differ in four values by 0.0001.
`python report/make_tables.py` (default folder) prints every number of the report from this folder.
