"""Revisione F1: stime a 10 fold con t-test corretto di Nadeau e Bengio e IC con bootstrap gerarchico.

Uso: python tools/revisione/f1_dieci_fold.py df.pkl analysis/revisione_2026-12
df.pkl = (righe per soggetto, job) da tools/aggregate.load_inputs su tutti gli zip.

Versioni: "123" = tutti i soggetti; "103" = senza i soggetti di validazione dello split fisso (id 80-99, cioè
81-100 contando da 1), esclusi dalla valutazione di ogni fold (il training dei fold non cambia).
Statistica per fold di soggetti k: d_k = media sui soggetti di test del fold (prima media per soggetto sui 3 fold di
clip e sui seed). t = mean(d) / sqrt((1/J + n2/n1) var(d)), J = 10, gl = 9; n2 = soggetti di test per fold (media),
n1 = soggetti di training per fold esclusa la validazione (media). Contro il caso: unilaterale; confronti:
bilaterale. IC 95%: bootstrap gerarchico (fold, poi soggetti nel fold), 10 000 ricampionamenti, seed 20261222.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, ".")
from pianob.data.splits import make_split  # noqa: E402

J, N_BOOT, SEED = 10, 10_000, 20261222
VAL_FIXED = set(range(80, 100))
CHANCE = {"emo9": 1 / 9, "val2": 0.5, "sr_val_bin": 0.5, "sr_aro_bin": 0.5, "sr_argmax8": 1 / 8}
NAMES = {"de_asym_lr_zsub": "DE + z-score", "de_asym_lr": "DE", "tsception_ea": "TSception + EA (tuned)",
         "tsception_ding_ea": "TSception + EA (original, 10 s)", "reve_base": "REVE",
         "cbramod_ft_official": "CBraMod", "cbramod_lora_r2": "CBraMod (LoRA)", "eegnet_lawhern_ea": "EEGNet + EA"}


def fold_sizes(protocol, keep):
    n1, n2 = [], []
    for k in range(J):
        sp = make_split(protocol, k * 3 if protocol.endswith("_lco") else k)
        k2 = len([s for s in sp.test_subjects if s in keep])
        if k2:                      # nella versione 103 il fold 7 (soggetti 84-95) resta vuoto: J = 9
            n1.append(len(sp.train_subjects))
            n2.append(k2)
    return float(np.mean(n1)), float(np.mean(n2))


def subj_values(df, config, protocol, task, variant, cond):
    d = df[(df.config == config) & (df.protocol == protocol) & (df.task == task) & (df.variant == variant)
           & (df.test_condition == cond)]
    if d.empty:
        return None
    d = d.assign(sfold=d.fold // 3 if protocol.endswith("_lco") else d.fold)
    s = d.groupby(["subject", "sfold"]).ba_win.mean().reset_index()     # media su fold di clip e seed
    return s, sorted(d.seed.unique()), d.fold.nunique()


def perm_mean(df, config, protocol, task, cond):
    """Media per soggetto su tutte le permutazioni disponibili (varianti permK)."""
    d = df[(df.config == config) & (df.protocol == protocol) & (df.task == task)
           & df.variant.str.fullmatch(r"perm\d+") & (df.test_condition == cond)]
    if d.empty:
        return None
    d = d.assign(sfold=d.fold // 3 if protocol.endswith("_lco") else d.fold)
    return d.groupby(["subject", "sfold"]).ba_win.mean().reset_index(), d.variant.nunique()


def nb_and_boot(x: pd.DataFrame, n1, n2, alternative, rng):
    """x: colonne subject, sfold, v (valore per soggetto). Ritorna media, IC, t, p."""
    dk = x.groupby("sfold").v.mean()
    var = dk.var(ddof=1) * (1 / len(dk) + n2 / n1)
    t = dk.mean() / np.sqrt(var)
    df_ = len(dk) - 1
    p = stats.t.sf(t, df_) if alternative == "greater" else 2 * stats.t.sf(abs(t), df_)
    groups = [g.v.values for _, g in x.groupby("sfold")]
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        fs = rng.integers(0, len(groups), len(groups))
        vals = [groups[f][rng.integers(0, len(groups[f]), len(groups[f]))] for f in fs]
        boots[b] = np.concatenate(vals).mean()
    return float(x.v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(t), df_, float(p)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out, m = np.empty_like(p), 0.0
    for i, k in enumerate(o):
        m = max(m, min(1.0, (len(p) - i) * p[k]))
        out[k] = m
    return out


def main(dfpath, outdir):
    df, _ = pickle.load(open(dfpath, "rb"))
    out = Path(outdir)
    rows = []
    for version, keep in (("123", set(range(123))), ("103", set(range(123)) - VAL_FIXED)):
        rng = np.random.default_rng(SEED)
        n1, n2 = fold_sizes("lnso10_lco", keep)

        def est(family, label, task, cond, x, chance, alternative, seeds, n_perm=None, kind="vs_chance"):
            x = x[x.subject.isin(keep)]
            m, lo, hi, t, gl, p = nb_and_boot(x, n1, n2, alternative, rng)
            rows.append({"version": version, "decoder": label, "protocol": "lnso10_lco", "task": task,
                         "condition": cond, "estimate": kind, "n_subjects": x.subject.nunique(),
                         "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)), "n_perm": n_perm,
                         "mean": m + (chance if kind == "vs_chance" else 0), "diff": m,
                         "ci_low": lo, "ci_high": hi, "t": t, "df": gl, "p_raw": p, "holm_family": family})

        # A. emo9, seen e unseen contro il caso
        emo = ["de_asym_lr_zsub", "tsception_ea", "reve_base", "cbramod_lora_r2", "cbramod_ft_official"]
        sv = {}
        for c in emo:
            for cond in ("seen", "unseen"):
                r = subj_values(df, c, "lnso10_lco", "emo9", "base", cond)
                s, seeds, _ = r
                sv[(c, cond)] = s
                est(f"emo9_{cond}_vs_chance", NAMES[c], "emo9", cond, s.assign(v=s.ba_win - 1 / 9), 1 / 9, "greater",
                    seeds)
        # B. confronti appaiati sulle clip nuove (stessi confronti di new_clip_tests)
        pairs = [("de_asym_lr_zsub", "tsception_ea"), ("de_asym_lr_zsub", "reve_base"),
                 ("de_asym_lr_zsub", "cbramod_lora_r2"), ("de_asym_lr_zsub", "cbramod_ft_official"),
                 ("tsception_ea", "reve_base"), ("reve_base", "cbramod_lora_r2"),
                 ("reve_base", "cbramod_ft_official"), ("cbramod_ft_official", "cbramod_lora_r2")]
        for a, b in pairs:
            x = sv[(a, "unseen")].merge(sv[(b, "unseen")], on=["subject", "sfold"])
            est("emo9_unseen_paired", f"{NAMES[a]} - {NAMES[b]}", "emo9", "unseen",
                x.assign(v=x.ba_win_x - x.ba_win_y), 0, "two-sided", [], kind="paired")
        # C. memorizzazione e guadagno emotivo (clip viste, etichette permutate)
        for c in ("de_asym_lr_zsub", "tsception_ea"):
            pm, npm = perm_mean(df, c, "lnso10_lco", "emo9", "seen")
            seeds = sorted(df[(df.config == c) & (df.protocol == "lnso10_lco") & df.variant.str.fullmatch(r"perm\d+")].seed.unique())
            est("memorization", NAMES[c], "emo9", "seen_permuted", pm.assign(v=pm.ba_win - 1 / 9), 1 / 9, "greater",
                seeds, n_perm=npm, kind="memorization")
            x = sv[(c, "seen")].merge(pm, on=["subject", "sfold"])
            est("emotion_gain", NAMES[c], "emo9", "seen", x.assign(v=x.ba_win_x - x.ba_win_y), 0, "greater", seeds,
                n_perm=npm, kind="emotion_gain")
        # D. valenza binaria
        for c in ("de_asym_lr_zsub", "de_asym_lr", "tsception_ea"):
            for cond in ("seen", "unseen"):
                s, seeds, _ = subj_values(df, c, "lnso10_lco", "val2", "base", cond)
                est(f"val2_{cond}_vs_chance", NAMES[c], "val2", cond, s.assign(v=s.ba_win - .5), .5, "greater", seeds)
        # E. self-report
        for task in ("sr_val_bin", "sr_aro_bin"):
            for c in ("de_asym_lr_zsub", "tsception_ding_ea", "cbramod_ft_official"):
                for cond in ("seen", "unseen"):
                    s, seeds, _ = subj_values(df, c, "lnso10_lco", task, "base", cond)
                    est(f"{task}_{cond}_vs_chance", NAMES[c], task, cond, s.assign(v=s.ba_win - .5), .5, "greater",
                        seeds)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for (_, fam), g in res.groupby(["version", "holm_family"]):
        res.loc[g.index, "p_holm"] = holm(g.p_raw.values)
    res.to_csv(out / "f1_dieci_fold.csv", index=False)

    # F. quota di soggetti sopra il caso sulle clip nuove
    frac = []
    for version, keep in (("123", set(range(123))), ("103", set(range(123)) - VAL_FIXED)):
        for c in emo:
            s, _, _ = subj_values(df, c, "lnso10_lco", "emo9", "base", "unseen")
            s = s[s.subject.isin(keep)]
            frac.append({"version": version, "decoder": NAMES[c], "n_subjects": s.subject.nunique(),
                         "frac_above_chance": float((s.ba_win > 1 / 9).mean())})
    pd.DataFrame(frac).to_csv(out / "f1_quota_sopra_caso.csv", index=False)

    # G. differenza minima rilevabile: stessa definizione del codice (mde_paired: (t_.975 + t_.80) * SD / sqrt(n)),
    # con la varianza di Nadeau e Bengio al posto di SD^2 / n; coppia TSception - DE su lnso10 (clip condivise).
    sdd = []
    for version, keep in (("123", set(range(123))), ("103", set(range(123)) - VAL_FIXED)):
        a, _, _ = subj_values(df, "tsception_ea", "lnso10", "emo9", "base", "all")
        b, _, _ = subj_values(df, "de_asym_lr", "lnso10", "emo9", "base", "all")
        x = a.merge(b, on=["subject", "sfold"])
        x = x[x.subject.isin(keep)]
        dk = (x.ba_win_x - x.ba_win_y).groupby(x.sfold).mean()
        m1, m2 = fold_sizes("lnso10", keep)
        se = np.sqrt(dk.var(ddof=1) * (1 / len(dk) + m2 / m1))
        k = stats.t.ppf(.975, len(dk) - 1) + stats.t.ppf(.80, len(dk) - 1)
        sd_s = (x.ba_win_x - x.ba_win_y).std(ddof=1)
        n = len(x)
        old = (stats.t.ppf(.975, n - 1) + stats.t.ppf(.80, n - 1)) * sd_s / np.sqrt(n)
        sdd.append({"version": version, "pair": "TSception + EA (tuned) - DE", "protocol": "lnso10", "J": len(dk),
                    "n1": m1, "n2": m2, "sdd_nadeau_bengio": float(k * se), "sdd_wilcoxon_definition": float(old)})
    pd.DataFrame(sdd).to_csv(out / "f1_differenza_minima.csv", index=False)
    print(res.groupby("version").size(), pd.DataFrame(sdd))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
