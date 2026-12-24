"""Revisione: analisi della coda R4 (F8 b-e, F10). Uso: python tools/revisione/r4_runs.py df.pkl analysis/revisione_2026-12
Confronti appaiati e test contro il caso: Wilcoxon sui 23 soggetti di test (split fisso), come nel resto della tesi."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "tools/revisione")
from f1_dieci_fold import holm  # noqa: E402
from pianob.eval.stats import paired_test  # noqa: E402

E = "eegnet_lawhern_ea"


def sel(df, c, p, task="emo9", var="base", cond="all"):
    return df[(df.config == c) & (df.protocol == p) & (df.task == task) & (df.variant == var) & (df.test_condition == cond)]


def per_subj(d):
    return d.groupby("subject").ba_win.mean()


def seeds_info(d):
    ps = d.groupby("seed").ba_win.mean()
    return " ".join(map(str, sorted(d.seed.unique()))), (ps.std(ddof=1) if len(ps) > 1 else np.nan)


def main(dfp, outdir):
    df, _ = pickle.load(open(dfp, "rb"))
    out = Path(outdir)
    rows = []

    def row(block, label, d, ref=None, chance=None, alt="two-sided"):
        s = per_subj(d)
        seeds, sd = seeds_info(d)
        r = {"block": block, "estimate": label, "n_subjects": len(s), "seeds": seeds, "ba": s.mean(), "sd_between_seeds": sd}
        if ref is not None:
            idx = s.index.intersection(ref.index)
            t = paired_test(s[idx].values, ref[idx].values, alternative=alt)
            r.update(reference_ba=ref[idx].mean(), diff=t["mean_diff"], ci_low=t["ci95"][0], ci_high=t["ci95"][1], p=t["p"])
        elif chance is not None:
            t = paired_test(s.values, np.full(len(s), chance), alternative=alt)
            r.update(reference_ba=chance, diff=t["mean_diff"], ci_low=t["ci95"][0], ci_high=t["ci95"][1], p=t["p"])
        rows.append(r)

    # F8 (b) canali, split_fm
    base = per_subj(sel(df, E, "split_fm"))
    row("F8b channels", "all channels, full band", sel(df, E, "split_fm"))
    row("F8b channels", "without 8 border channels", sel(df, E, "split_fm", var="noedge"), base)
    r8 = df[(df.config == E) & (df.protocol == "split_fm") & (df.task == "emo9") & df.variant.str.fullmatch(r"rand8d\d")
            & (df.test_condition == "all")]
    row("F8b channels", "without 8 random channels (3 draws)", r8, base)
    row("F8b channels", "all channels, 4-30 Hz", sel(df, E, "split_fm", var="bp4-30"), base)
    b430 = per_subj(sel(df, E, "split_fm", var="bp4-30"))
    row("F8b channels", "4-30 Hz without border", sel(df, E, "split_fm", var="bp4-30_noedge"), b430)
    r8b = df[(df.config == E) & (df.protocol == "split_fm") & (df.task == "emo9")
             & df.variant.str.fullmatch(r"bp4-30_rand8d\d") & (df.test_condition == "all")]
    row("F8b channels", "4-30 Hz without 8 random channels (3 draws)", r8b, b430)
    row("F8b channels", "4-30 Hz: random minus border (edge effect, H4 test)", r8b,
        per_subj(sel(df, E, "split_fm", var="bp4-30_noedge")))
    # F8 (c) finestra 4 s
    for cond in ("seen", "unseen"):
        row("F8c window", f"EEGNet + EA 4 s, {cond}", sel(df, "eegnet_lawhern_ea_w4", "split_fm_lco", cond=cond),
            per_subj(sel(df, E, "split_fm_lco", cond=cond)))
    row("F8c window", "EEGNet + EA 4 s, unseen vs chance", sel(df, "eegnet_lawhern_ea_w4", "split_fm_lco", cond="unseen"),
        chance=1 / 9, alt="greater")
    # F8 (d) valenza binaria, (e) self-report
    for task, ch, block in (("val2", .5, "F8d binary valence"), ("sr_val_bin", .5, "F8e self-report"),
                            ("sr_aro_bin", .5, "F8e self-report"), ("sr_argmax8", 1 / 8, "F8e self-report")):
        for cond in ("seen", "unseen"):
            row(block, f"{task} {cond} vs chance", sel(df, E, "split_fm_lco", task, cond=cond), chance=ch, alt="greater")
    eu = per_subj(sel(df, E, "split_fm_lco", "val2", cond="unseen"))
    for c in ("de_asym_lr_zsub", "cbramod_ft_official", "reve_base", "tsception_ea"):
        row("F8d binary valence", f"val2 unseen: {c} vs EEGNet + EA", sel(df, c, "split_fm_lco", "val2", cond="unseen"), eu)
    # F10 seed aggiuntivi
    for c, p, cond in ((E, "split_fm_within", "all"), ("tsception_ding_ea", "split_fm_within", "all"),
                       ("cbramod_ft_official", "split_fm_within", "all"), ("reve_base", "split_fm_within", "all"),
                       ("cbramod_ft_official_w4", "split_fm_lco", "seen"), ("cbramod_ft_official_w4", "split_fm_lco", "unseen"),
                       ("tsception_ding_ea_w4", "split_fm_lco", "seen"), ("tsception_ding_ea_w4", "split_fm_lco", "unseen"),
                       ("tsception_ding_ea_w2", "split_fm_lco", "seen"), ("tsception_ding_ea_w2", "split_fm_lco", "unseen")):
        row("F10 seeds", f"{c} {p} {cond}", sel(df, c, p, cond=cond))
    r = pd.DataFrame(rows)
    r["p_holm_block"] = np.nan
    for _, g in r[r.p.notna()].groupby("block"):
        r.loc[g.index, "p_holm_block"] = holm(g.p.values)
    r.to_csv(out / "f8_f10_r4.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.drop(columns=["block"]).round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
