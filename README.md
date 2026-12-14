# When Does FAD Prefer Averaged Diffusion Samples? Revisiting the FID Pitfalls of Lecture 19

Code and data for the ECE430-758 (Generative Diffusion Models, Fall 2026) mini-project, Track E (evaluation, L19–20).
Report: [`report_en.pdf`](report_en.pdf).

## Layout

| Path | Contents |
|---|---|
| `l19/` | Reproduction of Lecture 19, Figures 1 and 3 (Section 2), and the sensitivity analysis |
| `data/` | VCTK utterance manifest and the script that extracts exactly those files |
| `stage7/` | AudioSR generation, scoring, FAD embeddings, calibration check and the level-matched control (GPU) |
| `stage7_local_5090b/` | **Results used in the report**: the final run of every GPU step on one RTX 5090 with the seed-preserving batched sampler (FP32): per-clip scores, FAD∞ analyses, calibration statistics, intervention quality checks (see `NOTE.md`) |
| `stage7_local/` | The original runs (GTX 1080 Ti, RTX 2080 Ti), which also include FlashSR, MossFormer2-SR and VGGish (not in the report) |
| `stage7_local_5090/` | A rerun of the original runs on one RTX 5090 without batching, and the bf16/batching check |
| `report/` | FAD/FAD∞ implementation, analyses, figures and the script that prints every number of the report |
| `listening/` | A/B listening by the author (order hidden per trial, hypotheses known; anecdotal): answers, trial metadata and the analysis script |
| `prereg/` | The Result 3 decision rule as written before the level-matched results were computed (verbatim excerpt of the analysis plan, with timestamps) |
| `env/` | `pip freeze` of the two GPU environments (AudioSR; fadtk + scoring) |

Subfolders of `stage7_local*/`: `main/` = 500 clips (20 speakers) at CFG scale 3.5 (Table 1, measurement check); `gsweep/` = CFG-scale sweep 1.0/2.0/3.5/5.0 on 150 clips (6 speakers) (Results 1–2); `slm_gsweep/`, `slm_main/`, `slm_main50/` = 8 seeds and the level-matched control for the sweep and the 500-clip runs at CFG 3.5 and 5.0 (tolerance T, Results 1 and 3).

## Report sections and script labels

The report asks one question (across CFG scales, when does FAD∞ prefer the 8-sample waveform average to a single sample, and what embedding-space property co-varies with that preference?). Results 1–3 are exploratory (CFG sweep and 500-clip reversal, high-band calibration, energy-swap control), Result 4 is a precision–recall analysis of the 500-clip runs with recorded predictions, and Result 5 is a prospective test on 8 held-out speakers (predictions in `report/PLAN_heldout.md`, committed before generation). `report/make_tables.py` prints each section under the report's names; `report/SUPPLEMENT.md` collects the details behind Results 1–3 and the baseline check. All intervals use the t quantile on (speakers − 1) degrees of freedom.

## Regenerate every number, figure and table (CPU, minutes)

Requires [uv](https://docs.astral.sh/uv/). CPU versions used: Python 3.13.5 with `requirements-cpu.txt` (numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2). Commands below write it as `uv run --no-project --with-requirements requirements-cpu.txt` (from a subfolder: `../requirements-cpu.txt`).

| Report item | Command (from the repository root) |
|---|---|
| **All numbers of the report and `report/SUPPLEMENT.md`** (rounding as in the report) | `uv run --no-project --with-requirements requirements-cpu.txt python report/make_tables.py` (another results folder: add e.g. `stage7_local`) |
| Listening test (listener check: 9:1, p = 0.021; metric agreement; CFG 5.0 3:0) | `cd listening && uv run --no-project python analyze.py` |
| Section 2 numbers, Fig. 1 data (seeds 0–4) | `cd l19 && uv run --no-project --with-requirements ../requirements-cpu.txt python l19_repro.py --out results.json` |
| Section 2 sensitivity analysis (s/c × k, seeds 0–2) | `cd l19 && uv run --no-project --with-requirements ../requirements-cpu.txt python l19_ablation.py ablation.json` |
| Fig. 1 and Fig. 2 | `cd report && uv run --no-project --with-requirements ../requirements-cpu.txt python make_figs.py ../figs` (another results folder: `RI039_LOCAL=stage7_local`) |
| Table 1 distortion metrics and LSD interval (speaker-cluster bootstrap, B = 4000) | `cd report && uv run --no-project --with-requirements ../requirements-cpu.txt python speaker_bootstrap.py ../stage7_local_5090b/main/scores.jsonl ../stage7_local_5090b/speaker_bootstrap.json` |
| Calibration check (Result 2: ρ_s0, ρ_ss, spread–skill ratio) | `stage7_local_5090b/{main,gsweep}/posterior.json` |
| Result 3 share intervals (speaker ratio jackknife, t19) | `uv run --no-project --with-requirements requirements-cpu.txt python report/share_ci.py` |

`make_tables.py` reads `<results folder>/*/fad_analysis.json`, `quality.json`, `scores.jsonl`, `speaker_bootstrap.json` and `main/m_curve_clap.json` (for `stage7_local`: `report/speaker_bootstrap.json`, `report/m_curve_clap.json`); rows and contrasts of systems a folder does not contain are skipped. These were produced from the fadtk embeddings (CLAP, EnCodec 48 kHz, VGGish; several GB, not included) by:

| JSON | Command |
|---|---|
| `stage7_local/main/fad_analysis.json` (Table 1 FAD∞, measurement check) | `python report/fad_analysis.py <main fadin root> out.json --models clap-laion-audio encodec-emb-48k vggish --all-systems` |
| `stage7_local/slm_gsweep/fad_analysis.json` (Results 1 and 3) | `python report/fad_analysis.py <slm gsweep root> out.json --models clap-laion-audio encodec-emb-48k --runs g10 g20 g35 g50` |
| `stage7_local/slm_main/fad_analysis.json` (Result 3) | `python report/fad_analysis.py <slm main root> out.json --models clap-laion-audio encodec-emb-48k --runs g35` |
| `stage7_local/slm_main50/fad_analysis.json` (Results 1 and 3) | `python report/fad_analysis.py <slm main50 root> out.json --models clap-laion-audio encodec-emb-48k --runs g50` |
| `stage7_local/slm_main50/fad_analysis_env.json` (Result 3 band-wise, post-hoc) | `python report/fad_analysis.py <slm main50 root> out.json --models clap-laion-audio encodec-emb-48k --runs g35 g50` after `stage7_envelope.py` |
| `report/clap_pr_jk.json` (Result 4 / Table 2, CLAP; predictions recorded in `report/PLAN_result4.md` before the run) | `python report/prep_fadin_pr.py --config stage7/configs/stage7_g50main.json`, then `python stage7/src/stage7_fad.py --config stage7/configs/stage7_g50main.json --set 'fad.models=["clap-laion-audio"]' --set fad.scores=false`, then `cd report && python clap_pr_jk.py ../runs/stage7_g50main/fadin clap_pr_jk.json --runs g35 g50` |
| `report/encodec_pr_jk.json` (Result 4 / Table 2, EnCodec; predictions recorded after the CLAP results, before EnCodec embeddings; file recorded in `report/PLAN_result4_encodec.md` before the run) | `python stage7/src/stage7_fad.py --config stage7/configs/stage7_g50main.json --set 'fad.models=["encodec-emb-48k"]' --set fad.scores=false`, then `cd report && python clap_pr_jk.py ../runs/stage7_g50main/fadin encodec_pr_jk.json --runs g35 g50 --embedding encodec-emb-48k --stride 150` |
| `report/m_curve_clap.json` (measurement check, Fig. 2a) | `python report/m_curve.py <main fadin root> m_curve_clap.json` |
| `stage7_local/main/lsd_nvsr.json` (LSD under the AudioSR/NVSR definition, Section 3 Setup) | `python report/lsd_nvsr.py <main fadin root> out.json --systems sinc16k flashsr mfsr asr_g35_s0 asr_g35_s1 asr_g35_mean2 asr_g35_mean4 asr_g35_mean8 asr_g35_magmean8 alt` |
| `stage7_local/paper_protocol.json` (baseline check under the published protocol: NVSR test speakers p360–p376, s5, first 10 mic1 files each from VCTK 0.92) | GPU: `python stage7/src/stage7_paper_protocol.py --test-dir <80 flac> --out <dir> --samples 2` (AudioSR env) |
| `report/heldout/*.json` (Result 5: held-out speakers p360–p376 and s5, 8 x 25 clips; predictions in `report/PLAN_heldout.md`) | `python data/prepare_vctk_heldout.py <VCTK-Corpus-0.92.zip> ext_data/vctk_heldout`, then `python stage7/src/stage7_generate.py run --config stage7/configs/stage7_heldout.json`, then `python report/prep_fadin_pr.py --config stage7/configs/stage7_heldout.json`, `python stage7/src/stage7_fad.py --config stage7/configs/stage7_heldout.json`, then in `report/`: `clap_pr_jk.py` (CLAP; EnCodec with `--embedding encodec-emb-48k --stride 150`), `fad_analysis.py <fadin> fad_analysis.json --models clap-laion-audio encodec-emb-48k --runs g35 g50`, `lsd_jk.py <fadin> lsd_jk.json --runs g35 g50` |
| `report/r500/lsd_jk.json`, `report/r500/spread_skill_jk.json` (500-clip LSD at CFG 3.5 and 5.0; spread–skill above 8 kHz) | `python report/lsd_jk.py runs/stage7_g50main/fadin report/r500/lsd_jk.json --runs g35 g50`; `python stage7/src/stage7_posterior.py --config stage7/configs/stage7_g50main.json`, then `python report/spread_skill_jk.py runs/stage7_g50main/posterior_clips.jsonl report/r500/spread_skill_jk.json` |
| `report/paper_protocol_basic.json` (baseline check with the general checkpoint) | GPU: `python stage7/src/stage7_paper_protocol.py --test-dir <80 flac> --out <dir> --samples 2 --model basic` |
| `report/baseline_gap.json` (baseline check: where the LSD gap lies; level, alignment, silent frames, low band) | `python report/baseline_gap.py <80 reference flac> <paper_protocol out>/wav report/baseline_gap.json` (AudioSR env, CPU) |
| `report/gt_mel_anchor.json` (baseline check: AudioSR Table 1 GT-Mel row, reference mel through the public vocoder) | `python report/gt_mel_anchor.py <80 reference flac> report/gt_mel_anchor.json` (AudioSR env, CPU) |
| `report/baseline_settings.json` (baseline check: CFG, DDIM steps, eta, condition filter; plan and outcome in `report/PLAN_settings_split.md`) | GPU, one run per setting: `python stage7/src/stage7_paper_protocol.py --test-dir <80 flac> --out <dir>/<name> --samples 1 [--guidance G] [--steps S] [--eta E] [--filter cheby1]` (runs: default, cfg1, cfg2, cfg5, steps100, steps200, eta0, cheby, combo from `python report/baseline_settings.py combo <name>=<dir> ...`), then `python report/baseline_settings.py summarize report/baseline_settings.json <name>=<dir> ...` |
| `report/fad_split.json` (averaging effect split into the FAD mean and covariance terms; predictions in `report/PLAN_settings_split.md`) | after the Result 4 embeddings: `cd report && python fad_split.py ../runs/stage7_g50main/fadin fad_split.json --models clap-laion-audio encodec-emb-48k --runs g35 g50` |
| `report/addback.json` (add-back control run after the report, not in it: interpolation and phase-random arms; predictions and outcome in `report/PLAN_addback.md`) | `python stage7/src/stage7_addback.py --src runs/stage7_g50main/fadin --dst runs/stage7_addback/fadin --runs g35 g50` (add `--hb-only` for the post-hoc high-band-only arm), then `python stage7/src/stage7_fad.py --config stage7/configs/stage7_g50main.json --set 'out_dir="runs/stage7_addback"' --set 'fad.models=["clap-laion-audio","encodec-emb-48k"]' --set fad.scores=false --fadin runs/stage7_addback/fadin`, then `cd report && python addback.py ../runs/stage7_addback/fadin addback.json --models clap-laion-audio encodec-emb-48k --runs g35 g50` |
| `report/clap_pr.json` (CLAP precision/recall) | `python report/clap_pr.py <main fadin root> clap_pr.json` |

The sweep uses only the 150 references of its clips. An earlier sweep analysis had used a reference folder that still held the embeddings of all 500 clips; every sweep number in the report was recomputed with the 150 matching references (`report/fad_analysis.py` loads every system by the reference's file names, so a reference folder that does not match the systems now fails instead of silently enlarging the reference).

FAD∞ (`report/fadinf.py`) follows fadtk 1.1.0: frames drawn with replacement at 10 sizes from 50 to all frames, a linear fit in 1/n, and the eigenvalue matrix square root. `fad_analysis.py` averages 50 such draws, using the same random numbers for every system (common random numbers), and gives leave-one-speaker-out jackknife 95% intervals for paired differences.

## Full pipeline (GPU)

Each step runs on one GPU. Run every command from the repository root: `data_dir` and `out_dir` in `stage7/configs/*.json` are relative to it (`ext_data/vctk_s7`, `runs/…`). Optional environment variables: `RI039_ROOT` (default: repository root), `RI039_THREADS` (CPU threads, default 8), `RI039_PROGRESS_FILE` (progress JSON), `RI039_CUDA_MEM_FRACTION` (per-process GPU memory cap), `RI039_PYDEPS` (extra package folder, e.g. for CDPAM).

1. Data: download VCTK 0.92 (`VCTK-Corpus-0.92.zip`, CC BY 4.0) and run `python data/prepare_vctk.py VCTK-Corpus-0.92.zip ext_data/vctk_s7` (20 speakers × 25 utterances, mic1, first 5 s; 48 kHz references, 16 kHz inputs by decimation; plus the mismatched utterances of the negative control).
2. Environments: `env/audiosr-freeze.txt` (AudioSR 0.0.7) and `env/fad-freeze.txt` (fadtk 1.1.0, scoring; torch 2.7.0+cu126).
3. Generation: `python stage7/src/stage7_generate.py run --config stage7/configs/stage7.json` (AudioSR `speech`, DDIM 50 steps, η = 1, K = 8 samples per clip, seed 20261130). CFG-scale sweep: `stage7_gsweep.json`. CFG 5.0 on the 500 clips: `stage7_g50main.json`, run as three jobs with `--shard 0/3`, `1/3`, `2/3` (seeds depend only on run and clip index, so sharding does not change the outputs); link its `g35` folder to the main run first (`mkdir -p runs/stage7_g50main/audiosr && ln -s ../../stage7_dp/audiosr/g35 runs/stage7_g50main/audiosr/g35`).
4. Scoring (LSD, SI-SDR, PESQ-WB, CDPAM; our LSD floors window-normalized STFT power at 1e-10, `stage7/src/metrics_baseline.py`) and baselines: `python stage7/src/stage7_score.py baselines|score --config …` (MossFormer2-SR via ClearVoice: set `RI039_CLEARVOICE_DIR`).
5. FAD embeddings: `python stage7/src/stage7_fad.py --config …`.
6. Calibration check: `python stage7/src/stage7_posterior.py --config …`.
7. Seeds and level-matched control (tolerance T, Result 3): `python stage7/src/stage7_seeds_lm.py --config <config> --dst <root> --runs g10 g20 g35 g50`, then fadtk embeddings of `<root>` and `report/fad_analysis.py` as above. The script reads every written file back and records the achieved high-band energy, the change below 8 kHz, gain clamps and clipping in `quality.json` (summarized by `report/make_tables.py`: high-band error at most 0.114 dB (below 0.1 dB except CFG 5.0 on 500 clips), low-band energy change below 0.01 dB, no gain clamps; files with a pre-save peak above 0.999 differ from their round-trip copies by at most two except CFG 5.0 on 500 clips, where single at average energy has 16 vs. 21 and average at single energy 15 vs. 8 of 500).

Batched sampling (used for `stage7_local_5090b/`): add `--set 'audiosr.sampler="own"' --set audiosr.batch_size=8` to each generation command. Each batch element re-seeds exactly as in the one-sample-per-call path, so the samples equal those of AudioSR's own `generate_batch` up to batched-kernel rounding (waveform SNR about 110 dB in our check). The CPU-heavy scoring can be split with `stage7_score.py score --shard i/n` and merged with `stage7_score.py merge` (identical output).

Compute (measured, one RTX 5090, batch 8, FP32): generation of all 11,600 AudioSR samples (500 clips × 8 at CFG 3.5 and 5.0, 150 clips × 8 at CFG 1.0, 2.0 and 5.0) plus the published-protocol check 2.9 GPU-hours (0.82–0.90 s per sample), CLAP and EnCodec embeddings 0.9 GPU-hours: about 3.8 GPU-hours in total. Scoring, seeds and level-matched arms, the band-wise control, calibration and FAD∞ analyses run on the CPU. The original development runs (`stage7_local/`, one sample per call, GTX 1080 Ti and RTX 2080 Ti, with FlashSR, MossFormer2-SR and VGGish) took about 26 GPU-hours; the unbatched RTX 5090 rerun (`stage7_local_5090/`) 10.7.

## Use of generative AI

Claude (Anthropic) wrote most of the experiment and analysis code under the author's direction, ran the jobs, and drafted the report text. Codex (OpenAI) and Antigravity (Google) reviewed the analysis plan and the drafts (the reviewers named codex1 and AGY in `prereg/PLAN.md`). The author checked the experimental design, the numbers and the final text.

## License

MIT (see `LICENSE`). VCTK is distributed under CC BY 4.0 by its authors and is not included.
