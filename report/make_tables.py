"""Print every number of the report and report/SUPPLEMENT.md from the analysis JSONs, with the report's names and rounding.

Usage (from the repo root): python report/make_tables.py [results folder, default stage7_local_5090b]
Listening numbers: python listening/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
LOC = sys.argv[1] if len(sys.argv) > 1 else "stage7_local_5090b"
MODELS = (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 3), ("VGGish", "vggish", 3))
CFG = {"g10": "1.0", "g20": "2.0", "g35": "3.5", "g50": "5.0"}


def load(p):
    return json.loads((R / p).read_text())


# two-sided 95% t quantiles on (speakers - 1) d.f. (scipy.stats.t.ppf(0.975, df)); every interval in the report uses them
TQ = {5: 2.5706, 7: 2.3646, 19: 2.0930}


def ci(full, loso):
    loso = np.asarray(loso, float)
    n = len(loso)
    se = np.sqrt((n - 1) / n * np.sum((loso - loso.mean()) ** 2))
    return full, full - TQ[n - 1] * se, full + TQ[n - 1] * se


def tci(q):
    """t interval of a stored jackknife entry (value + loso)."""
    return ci(q["value"], q["loso"])


def fmt(x, d):
    return f"{x:+.{d}f}"


def fmt_ci(t, d):
    return f"{fmt(t[0], d)} [{fmt(t[1], d)}, {fmt(t[2], d)}]"


def table1():
    print("== Table 1 (500 clips, CFG 3.5)")
    boot = load(f"{LOC}/speaker_bootstrap.json" if (R / LOC / "speaker_bootstrap.json").exists() else "report/speaker_bootstrap.json")["systems"]
    fa = load(f"{LOC}/main/fad_analysis.json")["models"]
    rows = [("Sinc interpolation", "sinc16k"), ("FlashSR", "flashsr"), ("MossFormer2-SR", "mfsr"),
            ("AudioSR, single sample", "sample"), ("waveform average N=2", "asr_g35_mean2"),
            ("waveform average N=4", "asr_g35_mean4"), ("waveform average N=8", "asr_g35_mean8"),
            ("magnitude average N=8", "asr_g35_magmean8"), ("Negative control (mismatched)", "alt")]
    print(f"{'System':32s} {'LSD':>6s} {'SI-SDR':>6s} {'PESQ':>5s} {'CDPAM':>6s} {'CLAP':>7s} {'EnCodec':>7s} {'VGGish':>7s}")
    for name, s in rows:
        if s not in boot:  # reruns without the external baselines
            continue
        b = boot[s]
        fad_key = "asr_g35_s0" if s == "sample" else s
        fads = [f"{fa[m]['systems'][fad_key]['fad_inf_mean']:.{d}f}" if m in fa else "-" for _, m, d in MODELS]
        print(f"{name:32s} {b['lsd_full']['mean']:6.3f} {b['sisdr_db']['mean']:6.2f} {b['pesq_wb']['mean']:5.2f} "
              f"{b['cdpam_dist']['mean']:6.3f} {fads[0]:>7s} {fads[1]:>7s} {fads[2]:>7s}")
    s = fa["clap-laion-audio"]["systems"]
    d = lambda a, b: ci(s[a]["fad_inf_mean"] - s[b]["fad_inf_mean"], np.subtract(s[a]["loso"], s[b]["loso"]))  # noqa: E731
    print("caption: CLAP N=2 - single", fmt_ci(d("asr_g35_mean2", "asr_g35_s0"), 4))
    print("caption: CLAP N=4 - single", fmt_ci(d("asr_g35_mean4", "asr_g35_s0"), 4))
    print("caption: CLAP N=8 - single", fmt_ci(d("asr_g35_mean8", "asr_g35_s0"), 4))
    b = load("report/r500/lsd_jk.json")["runs"]["g35"]["avg_minus_s0"]
    print(f"caption: LSD N=8 - single {fmt_ci([b['value']] + b['ci95'], 3)} (speaker jackknife, t19; report/r500/lsd_jk.json)")
    return fa


def lsd_check():
    print("\n== LSD under the AudioSR/NVSR definition (report/lsd_nvsr.py; AudioSR paper Table 1, VCTK, 8 kHz cutoff:"
          " AudioSR-Speech 0.82, AudioSR 1.11, unprocessed 4.85)")
    d = load(f"{LOC}/main/lsd_nvsr.json")["systems"]
    for s in (s for s in ("sinc16k", "flashsr", "mfsr", "asr_g35_s0", "asr_g35_mean8") if s in d):
        print(f"{s:14s} ours {d[s]['ours']:.3f}  nvsr {d[s]['nvsr']:.2f}")
    pp = load(f"{LOC}/paper_protocol.json")
    print("Published protocol (stage7/src/stage7_paper_protocol.py; NVSR test speakers, 80 files, ssr_eval LSD):")
    for lp, v in pp["summary"].items():
        per_seed = []
        for j in range(pp["samples"]):
            spk = {}
            for r in pp["rows"]:
                if r["lowpass"] == lp:
                    spk.setdefault(r["speaker"], []).append(r["samples"][j]["raw"])
            per_seed.append(np.mean([np.mean(x) for x in spk.values()]))
        nf = load(f"{LOC}/paper_protocol_noise_floor.json")["values"]
        floors = ", ".join(f"{b}: {nf[f'unprocessed_{lp}_{b}']:.2f}" for b in ("16", "20", "24", "float"))
        outs = ", ".join(f"{nf[f'audiosr_s0_{lp}_{b}']:.2f}" for b in ("16", "20", "24", "float"))
        print(f"  {lp:5s} AudioSR-Speech raw {', '.join(f'{x:.2f}' for x in per_seed)} (per seed), gain-matched "
              f"{v['gain_matched']:.2f}; unprocessed by bit depth {floors}; AudioSR s0 by bit depth {outs}")


def e1(fa):
    print("\n== Measurement check (pitfall i) and tolerance T")
    m = load(f"{LOC}/main/m_curve_clap.json" if (R / LOC / "main/m_curve_clap.json").exists() else "report/m_curve_clap.json")["fit"]
    print(f"m-curve gen-gen intercept {m['gen_gen']['intercept']:.1e} slope {m['gen_gen']['slope']:.3f}; "
          f"gen-ref intercept {m['gen_ref']['intercept']:.4f}")
    s = fa["clap-laion-audio"]["systems"]
    sd = [v["fad_inf_mc_sd"] for k, v in s.items() if k.startswith("asr_g35_") and "mag" not in k]
    sw = [v["fad_inf_mc_sd"] for v in load(f"{LOC}/slm_gsweep/fad_analysis.json")["models"]["clap-laion-audio"]["systems"].values()]
    print(f"single-draw MC s.d. (CLAP, AudioSR single sample and waveform averages): 500 clips {min(sd):.4f}-{max(sd):.4f}, "
          f"150-clip sweep {min(sw):.4f}-{max(sw):.4f}")
    if "mfsr" in s:
        print("MossFormer2-SR - single (CLAP)", fmt_ci(ci(s["mfsr"]["fad_inf_mean"] - s["asr_g35_s0"]["fad_inf_mean"],
                  np.subtract(s["mfsr"]["loso"], s["asr_g35_s0"]["loso"])), 4))
    for root, runs in (("slm_main", ["g35"]), ("slm_main50", ["g50"]), ("slm_gsweep", list(CFG))):
        a = load(f"{LOC}/{root}/fad_analysis.json")["models"]["clap-laion-audio"]["runs"]
        print(f"T (CLAP, {root}):", ", ".join(f"CFG {CFG[r]} {a[r]['T']:.4f}" for r in runs))


def e2(fa):
    print("\n== Embedding checks (operating-point comparison used in report Result 1; rest not in the report)")
    for label, m, d, a, b in (("VGGish sinc - magmean8", "vggish", 3, "sinc16k", "asr_g35_magmean8"),
                              ("EnCodec control - FlashSR", "encodec-emb-48k", 2, "alt", "flashsr"),
                              ("EnCodec control - sinc", "encodec-emb-48k", 2, "alt", "sinc16k"),
                              ("EnCodec control - MossFormer2", "encodec-emb-48k", 2, "alt", "mfsr")):
        if m not in fa or a not in fa[m]["systems"] or b not in fa[m]["systems"]:
            continue  # reruns without VGGish and the external baselines
        s = fa[m]["systems"]
        print(label, fmt_ci(ci(s[a]["fad_inf_mean"] - s[b]["fad_inf_mean"], np.subtract(s[a]["loso"], s[b]["loso"])), d))
    g = load(f"{LOC}/slm_gsweep/fad_analysis.json")["models"]
    for name, m, d in (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 3)):
        r = g[m]["runs"]
        print(f"{name}: CFG 1.0 single {np.mean(r['g10']['seed_fad_inf']):.{d}f} +- {r['g10']['T']:.{d}f} (8 seeds) "
              f"vs CFG 5.0 mean8 {g[m]['systems']['asr_g50_mean8']['fad_inf_mean']:.{d}f}")


def e3():
    print("\n== Report Result 1 (150 clips, 6 speakers; and 500 clips)")
    rows = [json.loads(line) for line in (R / LOC / "gsweep/scores.jsonl").open()]
    for r in CFG:
        single = np.mean([np.mean([x["scores"][f"asr_{r}_s{j}"]["lsd_full"] for j in range(8)]) for x in rows])
        mean8 = np.mean([x["scores"][f"asr_{r}_mean8"]["lsd_full"] for x in rows])
        print(f"LSD CFG {CFG[r]}: single {single:.3f} -> mean8 {mean8:.3f}")
    g = load(f"{LOC}/slm_gsweep/fad_analysis.json")["models"]
    for name, m, d in (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 2)):
        for r in CFG:
            q = g[m]["runs"][r]["delta_orig"]
            print(f"{name} CFG {CFG[r]}: Delta {fmt(q['value'], d)}  LOSO sign same {q['loso_sign_same']}/{len(q['loso'])}")
    for root, r in (("slm_main", "g35"), ("slm_main50", "g50")):
        a = load(f"{LOC}/{root}/fad_analysis.json")["models"]
        for name, m, d in (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 2)):
            q = a[m]["runs"][r]["delta_orig"]
            print(f"{name} 500 clips CFG {CFG[r]} Delta", fmt_ci(tci(q), d),
                  f" LOSO sign same {q['loso_sign_same']}/{len(q['loso'])}")


def e4():
    print("\n== Supplement S1, energy-swap control (recorded T rule uses the z intervals of the plan; ratio = (F(s0att) - F(s0rt)) / Delta_rt, reported when |Delta_rt| > 2T and its sign is the same in every LOSO fold)")
    for root, runs in (("slm_main", ["g35"]), ("slm_main50", ["g50"]), ("slm_gsweep", list(CFG))):
        a = load(f"{LOC}/{root}/fad_analysis.json")["models"]
        qual = load(f"{LOC}/{root}/quality.json")
        for name, m, d in (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 2)):
            for r in runs:
                q = a[m]["runs"][r]
                T, drt = q["T"], q["delta_rt"]["value"]
                verdict = lambda k: ("inside" if -T < q[k]["ci95"][0] and q[k]["ci95"][1] < T else  # noqa: E731
                                     "outside" if q[k]["ci95"][0] > T or q[k]["ci95"][1] < -T else "straddles")
                stable = q["delta_rt"]["loso_sign_same"] == len(q["delta_rt"]["loso"])
                ratio = (f"{100 * q['att_effect']['value'] / drt:.0f}%" if abs(drt) > 2 * T and stable
                         else f"withheld ({100 * q['att_effect']['value'] / drt:.0f}%; |Delta_rt| <= 2T or sign unstable)")
                print(f"{root} {name} CFG {CFG[r]}: T {T:.{d}f}  Delta_rt {fmt_ci((drt, *q['delta_rt']['ci95']), d)} "
                      f"sign {q['delta_rt']['loso_sign_same']}/{len(q['delta_rt']['loso'])}  "
                      f"att effect {fmt(q['att_effect']['value'], d)}  ratio {ratio}")
                for k in ("r_att", "r_lm", "r_att_glob", "r_lm_glob"):
                    print(f"    {k:11s} {fmt_ci((q[k]['value'], *q[k]['ci95']), d)}  {verdict(k)} +-T")
        for r in runs:
            qq = qual["runs"][r]
            print(f"{root} quality CFG {CFG[r]}: |hb err| max att {qq['att_summary']['hb_err_db_abs_max']:.3f} "
                  f"lm {qq['lm_summary']['hb_err_db_abs_max']:.3f} dB; low-band change max "
                  f"{max(qq['att_summary']['low_change_db_abs_max'], qq['lm_summary']['low_change_db_abs_max']):.4f} dB; "
                  f"clamps {qq['clamp_att']}+{qq['clamp_lm']}; set-level gain {qq['glob_gain_db']['att']:.2f} dB")
            c = qual["clipped"]
            p = f"asr_{r}_"
            print(f"    files with peak > 0.999: s0 {c.get(p + 's0', 0)}, s0att {c.get(p + 's0att', 0)}, "
                  f"mean8 {c.get(p + 'mean8', 0)}, mean8lm {c.get(p + 'mean8lm', 0)}, ref {c.get('ref', 0)}")


def e4_env():
    print("\n== Supplement S1 band-wise (post-hoc; one gain per 1 kHz band above 8 kHz, stage7_envelope.py; T from slm_main / slm_main50)")
    a = load(f"{LOC}/slm_main50/fad_analysis_env.json" if (R / LOC / "slm_main50/fad_analysis_env.json").exists() else f"{LOC}/slm_main50/fad_analysis.json")["models"]
    Troot = {"g35": "slm_main", "g50": "slm_main50"}
    for name, m, d in (("CLAP", "clap-laion-audio", 4), ("EnCodec", "encodec-emb-48k", 2)):
        for r in ("g35", "g50"):
            q = a[m]["runs"][r]
            T = load(f"{LOC}/{Troot[r]}/fad_analysis.json")["models"][m]["runs"][r]["T"]
            drt = q["delta_rt"]["value"]
            verdict = lambda k: ("inside" if -T < q[k]["ci95"][0] and q[k]["ci95"][1] < T else  # noqa: E731
                                 "outside" if q[k]["ci95"][0] > T or q[k]["ci95"][1] < -T else "straddles")
            stable = q["delta_rt"]["loso_sign_same"] == len(q["delta_rt"]["loso"])
            share = 100 * q["env_att_effect"]["value"] / drt
            print(f"{name} CFG {CFG[r]}: Delta_rt {fmt_ci((drt, *q['delta_rt']['ci95']), d)}  env att effect "
                  f"{fmt_ci((q['env_att_effect']['value'], *q['env_att_effect']['ci95']), d)}  share "
                  f"{share:.0f}%{'' if abs(drt) > 2 * T and stable else ' (withheld)'}")
            for k in ("r_env_att", "r_env_lm"):
                print(f"    {k:9s} {fmt_ci((q[k]['value'], *q[k]['ci95']), d)}  {verdict(k)} +-T")
    s = load(f"{LOC}/slm_main50/quality_env.json")
    for r, v in s["summary"].items():
        print(f"quality CFG {CFG[r]}: band error p50/p95 att {v['env_att']['band_err_db_abs_p50']:.2f}/{v['env_att']['band_err_db_abs_p95']:.2f} "
              f"lm {v['env_lm']['band_err_db_abs_p50']:.2f}/{v['env_lm']['band_err_db_abs_p95']:.2f} dB; high-band total max "
              f"{max(v['env_att']['hb_err_db_abs_max'], v['env_lm']['hb_err_db_abs_max']):.3f} dB; low-band change max "
              f"{max(v['env_att']['low_change_db_abs_max'], v['env_lm']['low_change_db_abs_max']):.4f} dB; clamped bands {v['clamped_bands']}")
    c = s["clipped"]
    print("    files with peak > 0.999 (newly written):", ", ".join(f"{k} {v}" for k, v in sorted(c.items())))


def calib():
    print("\n== Supplement S2, calibration above 8 kHz (stage7_posterior.py; ratio = summed spread / summed K-corrected MSE of the mean)")
    for root, runs in (("main", ["g35"]), ("gsweep", list(CFG))):
        d = load(f"{LOC}/{root}/posterior.json")["runs"]
        for r in runs:
            h = d[r]["bands"]["high_8k_up"]
            print(f"{root} CFG {CFG[r]}: spread-skill {h['calibration_v_over_mse_mu']:.2f}  rho_s0 {h['corr_sample_ref']:.3f}  "
                  f"rho_ss {h['corr_between_samples']:.2f}  high-band level {h['energy_ratio_db']:+.1f} dB")


def result4():
    for f, name, plan in (("clap_pr_jk.json", "CLAP", "PLAN_result4.md"),
                          ("encodec_pr_jk.json", "EnCodec, every 150th frame", "PLAN_result4_encodec.md")):
        print(f"\n== Report Result 2 / Table 2 (t19 intervals; report/{f}; {name}, k = 3; predictions in report/{plan}; paired speaker jackknife)")
        d = load(f"report/{f}")
        jk = lambda e: fmt_ci([e["value"], e["value"] - TQ[19] * e["jk_se"], e["value"] + TQ[19] * e["jk_se"]], 3)  # noqa: E731
        for g, r in d["runs"].items():
            for pool in ("frames", "clipmean"):
                for m in ("precision", "recall"):
                    c = {k: r["changes"][f"{pool}_{m}_{k}"] for k in ("s0", "avg_minus_s0", "s1_minus_s0")}
                    print(f"CFG {CFG[g]} {pool} {m}: single {c['s0']['value']:.3f}  average - single {jk(c['avg_minus_s0'])}  "
                          f"sample 1 - sample 0 {jk(c['s1_minus_s0'])}")
        print("P2 single-sample precision, CFG 5.0 - 3.5:", jk(d["p2_s0_precision_g50_minus_g35"]))


def result5():
    """Held-out speakers (8, t7), 500-clip CFG 5.0 LSD and spread-skill, basic-checkpoint baseline (report/PLAN_heldout.md).
    Precision/recall intervals are rebuilt from the stored jackknife s.e. with the t quantile on (speakers - 1) d.f."""
    tq = load("report/heldout/lsd_jk.json")["runs"]["g35"]["s0"]["t_quantile"]  # t7, computed with scipy in lsd_jk.py
    tci = lambda e: fmt_ci([e["value"], e["value"] - tq * e["jk_se"], e["value"] + tq * e["jk_se"]], 3)  # noqa: E731
    lci = lambda e: fmt_ci([e["value"]] + e["ci95"], 3)  # noqa: E731
    print("\n== Report Result 3 (held-out speakers p360-p376 and s5, 8 x 25 clips; predictions in report/PLAN_heldout.md; t7 intervals)")
    fa = load("report/heldout/fad_analysis.json")["models"]
    for m, name in (("clap-laion-audio", "CLAP"), ("encodec-emb-48k", "EnCodec")):
        for g in ("g35", "g50"):
            e = fa[m]["runs"][g]["delta_orig"]
            print(f"{name} FAD-inf mean8 - s0, CFG {CFG[g]}: {fmt_ci([e['value']] + e['ci95_t'], 3)}")
    for f, name in (("clap_pr_jk.json", "CLAP"), ("encodec_pr_jk.json", "EnCodec (every 150th frame)")):
        d = load(f"report/heldout/{f}")
        for g in ("g35", "g50"):
            c = d["runs"][g]["changes"]
            print(f"{name} CFG {CFG[g]}: precision single {c['frames_precision_s0']['value']:.3f}, average - single "
                  f"{tci(c['frames_precision_avg_minus_s0'])}; recall average - single {tci(c['frames_recall_avg_minus_s0'])}")
        print(f"{name} single-sample precision, CFG 5.0 - 3.5: {tci(d['p2_s0_precision_g50_minus_g35'])}")
    for root, n in (("heldout", "held-out, 200 clips"), ("r500", "main 20 speakers, 500 clips")):
        d = load(f"report/{root}/lsd_jk.json")["runs"]
        for g in ("g35", "g50"):
            r = d[g]
            print(f"LSD ({n}) CFG {CFG[g]}: single {r['s0']['value']:.3f}, average {r['mean8']['value']:.3f}, "
                  f"average - single {lci(r['avg_minus_s0'])}")
    d = load("report/r500/spread_skill_jk.json")["runs"]
    for g in ("g35", "g50"):
        print(f"spread-skill above 8 kHz (500 clips) CFG {CFG[g]}: {lci(d[g] | {'value': d[g]['ratio']})}")
    b = load("report/paper_protocol_basic.json")["summary"]
    raw = (b["stft"]["raw"] + b["cheby"]["raw"]) / 2
    print(f"basic checkpoint raw LSD: stft {b['stft']['raw']:.3f}, cheby {b['cheby']['raw']:.3f}, mean {raw:.3f} "
          f"(paper AudioSR 1.11; rule: <= 1.21 speech-specific, >= 1.50 shared)")


if __name__ == "__main__":
    fa = table1()
    lsd_check()
    e1(fa)
    e2(fa)
    e3()
    e4()
    e4_env()
    calib()
    result4()
    result5()
