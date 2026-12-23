"""Revisione: analisi delle esecuzioni R1, R2, R3, R5 (F4, F5, F6, F7, F8 a, F9).

Uso: python tools/revisione/r_runs.py df.pkl zips.list analysis/revisione_2026-12
Confronti appaiati: Wilcoxon sui 23 soggetti (split_fm, split_fm_lco), t di Nadeau e Bengio sui 10 fold (lnso10_lco,
stessa procedura di f1_dieci_fold.py, versione 123 soggetti).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "tools/revisione")
from f1_dieci_fold import fold_sizes, nb_and_boot, holm  # noqa: E402
from pianob.eval.shortcuts import delta_stim, stim_decomposition  # noqa: E402
from pianob.eval.stats import paired_test  # noqa: E402

ALL = set(range(123))


def subj(df, c, p, task, var, cond):
    d = df[(df.config == c) & (df.protocol == p) & (df.task == task) & (df.variant == var) & (df.test_condition == cond)]
    if d.empty:
        return None
    d = d.assign(sfold=d.fold // 3 if p.endswith("_lco") else d.fold)
    return d.groupby(["subject", "sfold"]).ba_win.mean().reset_index()


def compare(df, c, p, task, var, cond, base="base", ref_config=None, rng=None):
    a, b = subj(df, c, p, task, var, cond), subj(df, ref_config or c, p, task, base, cond)
    if a is None or b is None:
        return None
    x = a.merge(b, on=["subject", "sfold"])
    row = {"config": c, "protocol": p, "task": task, "variant": var, "reference": f"{ref_config or c}:{base}",
           "condition": cond, "n_subjects": x.subject.nunique(), "ba_variant": x.ba_win_x.mean(),
           "ba_reference": x.ba_win_y.mean(), "diff": (x.ba_win_x - x.ba_win_y).mean()}
    if p.startswith("lnso10"):
        n1, n2 = fold_sizes(p, ALL)
        m, lo, hi, t, gl, pv = nb_and_boot(x.assign(v=x.ba_win_x - x.ba_win_y), n1, n2, "two-sided", rng)
        row.update(ci_low=lo, ci_high=hi, test="Nadeau-Bengio t", stat=t, p=pv)
    else:
        s = x.groupby("subject")[["ba_win_x", "ba_win_y"]].mean()
        r = paired_test(s.ba_win_x.values, s.ba_win_y.values)
        row.update(ci_low=r["ci95"][0], ci_high=r["ci95"][1], test="Wilcoxon", stat=np.nan, p=r["p"])
    return row


def main(dfp, zipsp, outdir):
    df, jobs = pickle.load(open(dfp, "rb"))
    out = Path(outdir)
    rng = np.random.default_rng(20261222)
    DE = "de_asym_lr_zsub"

    # F4: z-score non trasduttivo (e EA sulle clip viste)
    rows = []
    for var in ("zsubseen", "zsubneutral"):
        for p, task in (("split_fm_lco", "emo9"), ("lnso10_lco", "emo9"), ("lnso10_lco", "val2")):
            for cond in ("seen", "unseen"):
                rows.append(compare(df, DE, p, task, var, cond, rng=rng))
    for c in ("tsception_ding_ea", "eegnet_lawhern_ea"):
        for cond in ("seen", "unseen"):
            rows.append(compare(df, c, "split_fm_lco", "emo9", "easeen", cond, rng=rng))
    f4 = pd.DataFrame([r for r in rows if r])
    f4.to_csv(out / "f4_zscore_non_trasduttivo.csv", index=False)

    # F5: disgust ed EMG
    variants = ["base", "nohigh", "noedge", "noedge_nohigh"] + [f"rand8d{k}{s}" for k in range(3) for s in ("", "_nohigh")]
    conf = {}
    for j in jobs:
        p = j["job_id"].split("__")
        if len(p) == 6 and p[0] == DE and p[4] == "emo9" and p[5] in variants and "confusion_unseen" in j:
            key = (p[1], p[5])
            conf[key] = conf.get(key, 0) + np.asarray(j["confusion_unseen"], float)
    from pianob.figures import heat_table, iter_preds
    preds_all = iter_preds(open(zipsp).read().split())
    rows = []
    for p in ("lnso10_lco", "split_fm_lco"):
        for var in variants:
            r = compare(df, DE, p, "emo9", var, "unseen", rng=rng) if var != "base" else None
            u = subj(df, DE, p, "emo9", var, "unseen")
            C = conf.get((p, var))
            row = {"protocol": p, "variant": var, "ba_unseen": u.ba_win.mean() if u is not None else np.nan,
                   "diff_vs_base": r["diff"] if r else 0.0, "p_vs_base": r["p"] if r else np.nan,
                   "test": r["test"] if r else ""}
            if C is not None:
                R = C / C.sum(1, keepdims=True)
                row["disgust_recall_pct"] = 100 * R[1, 1]
                other = [k for k in range(9) if k != 1]
                row["other_as_disgust_pct"] = 100 * C[other, 1].sum() / C[other].sum()
            sub = {k.replace("__" + var, "__base"): v for k, v in preds_all.items()
                   if k.startswith(DE + "__" + p + "__") and k.endswith("__emo9__" + var)}
            t = heat_table(sub, DE, p) if sub else None
            if t is not None:
                cells = t["new"][[3, 4, 5]]          # clip 3-5 = disgust 1-3, colonne = finestre
                row["disgust_cells_mean_pct"] = float(np.nanmean(cells))
                row["disgust_cells_above_chance"] = int((cells > 100 / 9).sum())
                row["disgust_cells"] = " ".join(f"{v:.0f}" for v in cells.ravel())
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "f5_disgust_emg.csv", index=False)

    # F6: permutazioni, memorizzazione e guadagno emotivo; parità di dati
    rows = []
    for c, p in (("tsception_ding_ea", "split_fm_lco"), ("eegnet_lawhern_ea", "split_fm_lco"), ("tsception_ea", "split_fm_lco"),
                 ("de_asym_lr_zsub", "split_fm_lco"), ("cbramod_lora_r2", "split_fm_lco"), ("reve_base", "split_fm_lco")):
        d = delta_stim(df, c, p)
        pv = df[(df.config == c) & (df.protocol == p) & (df.task == "emo9") & df.variant.str.fullmatch(r"perm\d+")
                & (df.test_condition == "seen")]
        per_perm = pv.groupby("variant").ba_win.mean()
        dec = stim_decomposition(df, c) if c != "de_asym_lr_zsub" or True else {}
        rows.append({"config": c, "protocol": p, "n_perm": d.get("n_perm_runs"),
                     "ba_seen": d.get("seen_mean"), "ba_unseen": d.get("unseen_mean"),
                     "ba_seen_permuted_mean": per_perm.mean(), "ba_seen_permuted_sd_between_perm": per_perm.std(ddof=1),
                     "memorization_points": 100 * d.get("memorization_mean", np.nan),
                     "emotion_gain_points": 100 * d.get("emotion_gain_seen_mean", np.nan),
                     "unseen_above_chance_points": 100 * (d.get("unseen_mean", np.nan) - 1 / 9),
                     "matched_size_permuted": dec.get("ba_size_perm"),
                     "n_perm_sizematched": df[(df.config == c) & (df.protocol == "split_fm_sizematched")
                                              & df.variant.str.fullmatch(r"draw0_perm\d+")].variant.nunique(),
                     "novelty_corrected_points": 100 * dec["dstim_size_corr"]["mean_diff"] if "dstim_size_corr" in dec else np.nan,
                     "novelty_corrected_ci_low": 100 * dec["dstim_size_corr"]["ci95"][0] if "dstim_size_corr" in dec else np.nan,
                     "novelty_corrected_ci_high": 100 * dec["dstim_size_corr"]["ci95"][1] if "dstim_size_corr" in dec else np.nan,
                     "novelty_corrected_p": dec["dstim_size_corr"].get("p") if "dstim_size_corr" in dec else np.nan})
    pd.DataFrame(rows).to_csv(out / "f6_permutazioni.csv", index=False)

    # F7: artefatti
    rows = []
    for var in ("noart7", "clip200"):
        rows.append(compare(df, DE, "split_fm", "emo9", var, "all", rng=rng))
        for cond in ("seen", "unseen"):
            rows.append(compare(df, DE, "split_fm_lco", "emo9", var, cond, rng=rng))
    pd.DataFrame([r for r in rows if r]).to_csv(out / "f7_artefatti.csv", index=False)

    # F8 (a): EEGNet + EA a 10 fold
    n1, n2 = fold_sizes("lnso10_lco", ALL)
    rows = []
    E = "eegnet_lawhern_ea"
    for cond in ("seen", "unseen"):
        s = subj(df, E, "lnso10_lco", "emo9", "base", cond)
        m, lo, hi, t, gl, pv = nb_and_boot(s.assign(v=s.ba_win - 1 / 9), n1, n2, "greater", rng)
        rows.append({"estimate": f"BA {cond} vs chance", "mean": m + 1 / 9, "ci_low": lo + 1 / 9, "ci_high": hi + 1 / 9,
                     "t": t, "df": gl, "p": pv, "frac_above_chance": float((s.groupby('subject').ba_win.mean() > 1 / 9).mean())})
    pm = subj(df, E, "lnso10_lco", "emo9", "perm0", "seen")
    m, lo, hi, t, gl, pv = nb_and_boot(pm.assign(v=pm.ba_win - 1 / 9), n1, n2, "greater", rng)
    rows.append({"estimate": "memorization (seen, permuted labels) points", "mean": 100 * m, "ci_low": 100 * lo,
                 "ci_high": 100 * hi, "t": t, "df": gl, "p": pv})
    x = subj(df, E, "lnso10_lco", "emo9", "base", "seen").merge(pm, on=["subject", "sfold"])
    m, lo, hi, t, gl, pv = nb_and_boot(x.assign(v=x.ba_win_x - x.ba_win_y), n1, n2, "greater", rng)
    rows.append({"estimate": "emotion gain points", "mean": 100 * m, "ci_low": 100 * lo, "ci_high": 100 * hi,
                 "t": t, "df": gl, "p": pv})
    for other in ("de_asym_lr_zsub", "tsception_ea", "reve_base", "cbramod_lora_r2", "cbramod_ft_official"):
        a, b = subj(df, other, "lnso10_lco", "emo9", "base", "unseen"), subj(df, E, "lnso10_lco", "emo9", "base", "unseen")
        x = a.merge(b, on=["subject", "sfold"])
        m, lo, hi, t, gl, pv = nb_and_boot(x.assign(v=x.ba_win_x - x.ba_win_y), n1, n2, "two-sided", rng)
        rows.append({"estimate": f"unseen: {other} - EEGNet + EA", "mean": m, "ci_low": lo, "ci_high": hi,
                     "t": t, "df": gl, "p": pv})
    pd.DataFrame(rows).to_csv(out / "f8a_eegnet_dieci_fold.csv", index=False)

    # F9: REVE (seed 0-2)
    rows = []
    R = "reve_base"
    for var, p, cond in (("base", "split_fm_within", "all"), ("base", "split_fm", "all"), ("bp1-47", "split_fm", "all"),
                         ("bp2-47", "split_fm", "all"), ("bp4-47", "split_fm", "all"), ("bp0-4", "split_fm", "all"),
                         ("bp0-30", "split_fm", "all"), ("bp4-30", "split_fm", "all")):
        d = df[(df.config == R) & (df.protocol == p) & (df.task == "emo9") & (df.variant == var) & (df.test_condition == cond)]
        ps = d.groupby("seed").ba_win.mean()
        rows.append({"config": R, "protocol": p, "variant": var, "condition": cond, "n_subjects": d.subject.nunique(),
                     "seeds": " ".join(map(str, sorted(d.seed.unique()))), "ba": d.groupby("subject").ba_win.mean().mean(),
                     "sd_between_seeds": ps.std(ddof=1) if len(ps) > 1 else np.nan})
    for c in ("reve_base_w4", "reve_base"):
        for cond in ("seen", "unseen"):
            d = df[(df.config == c) & (df.protocol == "split_fm_lco") & (df.task == "emo9") & (df.variant == "base")
                   & (df.test_condition == cond)]
            ps = d.groupby("seed").ba_win.mean()
            rows.append({"config": c, "protocol": "split_fm_lco", "variant": "base", "condition": cond,
                         "n_subjects": d.subject.nunique(), "seeds": " ".join(map(str, sorted(d.seed.unique()))),
                         "ba": d.groupby("subject").ba_win.mean().mean(), "sd_between_seeds": ps.std(ddof=1)})
    f9 = pd.DataFrame(rows)
    full = f9[(f9.protocol == "split_fm") & (f9.variant == "base")].ba.iloc[0]
    f9["diff_vs_full_points"] = np.where(f9.protocol == "split_fm", 100 * (f9.ba - full), np.nan)
    f9.to_csv(out / "f9_reve.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:4])
