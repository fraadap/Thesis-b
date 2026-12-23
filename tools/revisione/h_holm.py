"""Revisione, terza parte: H1 (famiglie di Holm a 10 fold con EEGNet), H2 (guadagno emotivo a 23 soggetti con 10
permutazioni), H3 (novità corretta a 23 soggetti con Holm sui cinque decoder, e origine dei p in tesi).

Uso: python tools/revisione/h_holm.py df.pkl analysis/revisione_2026-12
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, ".")
sys.path.insert(0, "tools/revisione")
from f1_dieci_fold import NAMES, SEED, VAL_FIXED, fold_sizes, holm, nb_and_boot, perm_mean, subj_values  # noqa: E402
from pianob.eval.shortcuts import delta_stim, stim_decomposition  # noqa: E402
from pianob.eval.stats import paired_test  # noqa: E402

DEC5 = ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_lora_r2"]


def h3(df, out):
    rows = []
    for c in DEC5:
        d = stim_decomposition(df, c, "split_fm")
        x = d["dstim_size_corr"]
        v = np.array(x["per_subject"], float)          # arrotondati a 4 decimali da stim_decomposition
        n_perm = df[(df.config == c) & (df.protocol == "split_fm_sizematched")
                    & df.variant.str.fullmatch(r"draw\d+_perm\d+")].variant.nunique()
        rows.append({"decoder": NAMES[c], "n_subjects": x["n"], "n_perm_sizematched": n_perm,
                     "novelty_corr_pts": 100 * x["mean_diff"], "ci_low": 100 * x["ci95"][0], "ci_high": 100 * x["ci95"][1],
                     "p_wilcoxon_exact": x["p"],
                     "p_wilcoxon_rounded4": float(stats.wilcoxon(v, zero_method="wilcox").pvalue)})
    r = pd.DataFrame(rows)
    r["p_holm_5"] = holm(r.p_wilcoxon_exact.values)
    r.to_csv(out / "h3_novita_23.csv", index=False)
    return r


def h2(df, out):
    from pianob.figures import CHANCE9, F3_CFGS, subj
    rows = []
    for c, p in F3_CFGS:
        d = delta_stim(df, c, p)
        sub = pd.Index(d["subjects"])
        gain = subj(df, c, p, "seen").reindex(sub).values - (np.array(d["memorization"]) + CHANCE9)
        r = paired_test(gain, np.zeros_like(gain), alternative="greater")
        rows.append({"decoder": NAMES.get(c, c), "n_perm": d["n_perm_runs"], "gain_pts": 100 * r["mean_diff"],
                     "ci_low": 100 * r["ci95"][0], "ci_high": 100 * r["ci95"][1], "p_raw": r["p"]})
    r = pd.DataFrame(rows)
    r["p_holm_6"] = holm(r.p_raw.values)
    r.to_csv(out / "h2_guadagno_23.csv", index=False)
    return r


def h1(df, out):
    six = ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_lora_r2", "cbramod_ft_official"]
    pairs = [("de_asym_lr_zsub", "tsception_ea"), ("de_asym_lr_zsub", "reve_base"), ("de_asym_lr_zsub", "cbramod_lora_r2"),
             ("de_asym_lr_zsub", "cbramod_ft_official"), ("tsception_ea", "reve_base"), ("reve_base", "cbramod_lora_r2"),
             ("reve_base", "cbramod_ft_official"), ("cbramod_ft_official", "cbramod_lora_r2")]
    pairs += [(a, "eegnet_lawhern_ea") for a in ("de_asym_lr_zsub", "tsception_ea", "reve_base", "cbramod_lora_r2",
                                                 "cbramod_ft_official")]
    rows = []
    for version, keep in (("123", set(range(123))), ("103", set(range(123)) - VAL_FIXED)):
        rng = np.random.default_rng(SEED)
        n1, n2 = fold_sizes("lnso10_lco", keep)

        def add(fam, label, cond, x, chance, alt, kind, n_perm=None):
            x = x[x.subject.isin(keep)]
            m, lo, hi, t, gl, p = nb_and_boot(x, n1, n2, alt, rng)
            rows.append({"version": version, "holm_family": fam, "decoder": label, "condition": cond, "estimate": kind,
                         "n_subjects": x.subject.nunique(), "n_perm": n_perm, "value": m + chance,
                         "ci_low": lo + chance, "ci_high": hi + chance, "t": t, "df": gl, "p_raw": p})
        sv = {}
        for c in six:
            for cond in ("seen", "unseen"):
                s, _, _ = subj_values(df, c, "lnso10_lco", "emo9", "base", cond)
                sv[(c, cond)] = s
                add(f"emo9_{cond}_vs_chance_6", NAMES[c], cond, s.assign(v=s.ba_win - 1 / 9), 1 / 9, "greater", "BA")
        for a, b in pairs:
            x = sv[(a, "unseen")].merge(sv[(b, "unseen")], on=["subject", "sfold"])
            add("emo9_unseen_paired_13", f"{NAMES[a]} - {NAMES[b]}", "unseen", x.assign(v=x.ba_win_x - x.ba_win_y), 0,
                "two-sided", "difference")
        for c in ("de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea"):
            pm, npm = perm_mean(df, c, "lnso10_lco", "emo9", "seen")
            add("memorization_3", NAMES[c], "seen_permuted", pm.assign(v=pm.ba_win - 1 / 9), 0, "greater",
                "memorization", npm)
            x = sv[(c, "seen")].merge(pm, on=["subject", "sfold"])
            add("emotion_gain_3", NAMES[c], "seen", x.assign(v=x.ba_win_x - x.ba_win_y), 0, "greater", "emotion_gain", npm)
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for _, g in r.groupby(["version", "holm_family"]):
        r.loc[g.index, "p_holm"] = holm(g.p_raw.values)
    r.to_csv(out / "h1_dieci_fold_eegnet.csv", index=False)
    return r


if __name__ == "__main__":
    df, _ = pickle.load(open(sys.argv[1], "rb"))
    out = Path(sys.argv[2])
    pd.set_option("display.width", 250)
    print(h3(df, out).round(4).to_string())
    print(h2(df, out).round(4).to_string())
    r = h1(df, out)
    for _, x in r.iterrows():
        print(f"{x.version} {x.holm_family:24s} {x.decoder:48s} {x.value:.3f} [{x.ci_low:.3f},{x.ci_high:.3f}] p={x.p_raw:.2g} holm={x.p_holm:.2g}")
