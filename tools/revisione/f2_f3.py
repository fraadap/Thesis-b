"""Revisione F2 (disaggregazione per coorte) e F3 (seed, fold, permutazioni, variabilità tra seed).

Uso: python tools/revisione/f2_f3.py df.pkl analysis/revisione_2026-12
Coorte (definizione del prompt di revisione, NON verificata sui metadati): soggetti 1-61 (id 0-60) a 250 Hz,
62-123 (id 61-122) a 1000 Hz.
"""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COHORT_CUT = 61
NB, SEED = 10_000, 20261222
NAMES = {"de_asym_lr_zsub": "DE + z-score", "de_asym_lr": "DE", "tsception_ea": "TSception + EA (tuned)",
         "tsception_ding_ea": "TSception + EA (original, 10 s)", "reve_base": "REVE",
         "cbramod_ft_official": "CBraMod", "cbramod_lora_r2": "CBraMod (LoRA)", "eegnet_lawhern_ea": "EEGNet + EA"}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); m = 0.0
    for i, k in enumerate(o):
        m = max(m, min(1.0, (len(p) - i) * p[k])); out[k] = m
    return out


def boot_ci(v, rng):
    b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def f2(df, out):
    rng = np.random.default_rng(SEED)
    d = df[(df.task == "emo9") & (df.variant == "base") & (
        ((df.protocol == "lnso10_lco") & df.test_condition.isin(["seen", "unseen"])) |
        ((df.protocol == "lnso10") & (df.test_condition == "all")))]
    rows = []
    for (c, p), g in d.groupby(["config", "protocol"]):
        if g.subject.nunique() < 100 or c == "const_majority":
            continue
        per = g.groupby(["subject", "test_condition"]).ba_win.mean().unstack()
        conds = list(per.columns)
        if {"seen", "unseen"} <= set(conds):
            per["gap"] = per["seen"] - per["unseen"]
            conds.append("gap")
        for cond in conds:
            v = per[cond].dropna()
            coh = np.where(v.index < COHORT_CUT, "250 Hz (1-61)", "1000 Hz (62-123)")
            a, b = v[coh == "250 Hz (1-61)"].values, v[coh == "1000 Hz (62-123)"].values
            p_mw = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            for name, x in (("250 Hz (1-61)", a), ("1000 Hz (62-123)", b)):
                lo, hi = boot_ci(x, rng)
                rows.append({"decoder": NAMES.get(c, c), "config": c, "protocol": p, "condition": cond,
                             "cohort": name, "n": len(x), "mean": float(x.mean()), "ci_low": lo, "ci_high": hi,
                             "cohort_diff_250_minus_1000": float(a.mean() - b.mean()), "p_mannwhitney": p_mw})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for _, g in r.groupby(["protocol", "condition"]):
        first = g.drop_duplicates("config")
        h = dict(zip(first.config, holm(first.p_mannwhitney.values)))
        r.loc[g.index, "p_holm"] = g.config.map(h)
    r.to_csv(out / "f2_coorti.csv", index=False)
    return r


def f3(df, jobs, out):
    d = df.copy()
    d["perm_k"] = d.variant.str.extract(r"(?:^|_)perm(\d+)")[0]
    d["variant_group"] = d.variant.str.replace(r"(^|_)perm\d+", r"\1perm", regex=True)
    jt = {j["job_id"]: j.get("t") for j in jobs if j.get("t")}          # data dal record del job, se la riga non la ha
    jid = (d.config + "__" + d.protocol + "__f" + d.fold.astype(str) + "__s" + d.seed.astype(str) + "__" + d.task
           + "__" + d.variant)
    d["date"] = pd.to_datetime(d.t.fillna(jid.map(jt)), unit="s", errors="coerce").dt.date
    rows = []
    for k, g in d.groupby(["config", "protocol", "task", "variant_group", "test_condition"]):
        seeds = sorted(g.seed.unique())
        per_seed = g.groupby("seed").ba_win.mean()
        dates = g.date.dropna()
        rows.append({"config": k[0], "protocol": k[1], "task": k[2], "variant": k[3], "condition": k[4],
                     "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)), "n_folds": g.fold.nunique(),
                     "n_perm": g.perm_k.nunique() if g.perm_k.notna().any() else 0,
                     "n_subjects": g.subject.nunique(), "ba_mean": float(g.groupby("subject").ba_win.mean().mean()),
                     "ba_sd_between_seeds": float(per_seed.std(ddof=1)) if len(seeds) > 1 else np.nan,
                     "date_first": str(dates.min()) if len(dates) else "", "date_last": str(dates.max()) if len(dates) else ""})
    r = pd.DataFrame(rows)
    r.to_csv(out / "f3_seed_permutazioni.csv", index=False)
    return r


if __name__ == "__main__":
    df, jobs = pickle.load(open(sys.argv[1], "rb"))
    out = Path(sys.argv[2])
    r2 = f2(df, out)
    r3 = f3(df, jobs, out)
    print(len(r2), len(r3))
