# Rerun on one RTX 5090 (FP32) and a bf16/batch check

`stage7_local_5090/` repeats every GPU result of `stage7_local/` on a single RTX 5090 with the same code, configurations,
seeds and protocol (FP32, AudioSR `generate_batch` with one sample per call, DDIM 50, η = 1). Three sampling processes
shared the GPU (`--shard i/3`; seeds depend only on run and clip, so sharding does not change any sample). The sweep's
CFG 3.5 run reuses the first 150 clips of the main run, which have the same seeds. FlashSR, MossFormer2-SR and VGGish are
not rerun (not used in the report). Layout matches `stage7_local/`; `slm_main50/fad_analysis.json` holds both the
CFG 5.0 level-matched control and the band-wise check (runs g35 and g50).

Measured GPU time: generation of 11,600 samples plus the 320-sample published-protocol check 9.4 h, CLAP and EnCodec
embeddings 1.3 h, about 10.7 GPU-hours in total (scoring, seeds and level-matched arms, calibration and FAD-inf
analyses ran on the CPU).

`bf16_check.json`: 50 clips (every 10th clip index, 20 speakers), CFG 3.5 and 5.0, 8 samples, with the optional
seed-preserving batched sampler of `stage7_generate.py` (`audiosr.sampler = "own"`), compared with the FP32 samples of
the same seeds: batching only, bf16 UNet only, both, and both with a bf16 decoder and vocoder. Includes seconds per
sample, waveform SNR, LSD/SI-SDR/PESQ-WB differences and the 50-clip FAD-inf effect of averaging against the seed
tolerance T.
