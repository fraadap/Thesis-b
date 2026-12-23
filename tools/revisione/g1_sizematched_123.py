"""Revisione G1: novità corretta del blocco a 123 soggetti (Tab. 6.7) con t di Nadeau e Bengio e IC gerarchico.

Uso: python tools/revisione/g1_sizematched_123.py df.pkl analysis/revisione_2026-12
Δcorr_i = (BA_size,i - BA_perm,i) - (BA_unseen,i - 1/9) = `dstim_size_corr` di `stim_decomposition` (blocco H3 di
tools/aggregate.py), per soggetto mediato su fold di clip, seed ed estrazioni. d_k = media sui soggetti di test del fold
di soggetti k di lnso10_sizematched; test bilaterale; Holm sui due decoder.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "tools/revisione")
from f1_dieci_fold import SEED, holm, nb_and_boot  # noqa: E402
from pianob.data.splits import make_split  # noqa: E402
from pianob.eval.shortcuts import stim_decomposition  # noqa: E402

NAMES = {"de_asym_lr_zsub": "DE + z-score", "tsception_ea": "TSception + EA (tuned)"}


def main(dfp, outdir):
    df, _ = pickle.load(open(dfp, "rb"))
    # lnso10_sizematched ha 30 fold = 10 fold di soggetti x 3 fold di clip: fold di soggetti k = fold // 3
    sps = [make_split("lnso10_sizematched", 3 * k) for k in range(10)]
    sfold = {s: k for k, sp in enumerate(sps) for s in sp.test_subjects}
    n1 = float(np.mean([len(sp.train_subjects) for sp in sps]))
    n2 = float(np.mean([len(sp.test_subjects) for sp in sps]))
    rng = np.random.default_rng(SEED)
    rows = []
    for c in NAMES:
        d = stim_decomposition(df, c, base_protocol="lnso10")
        v = pd.Series(d["dstim_size_corr"]["per_subject"], index=d["subjects"])
        x = pd.DataFrame({"subject": v.index, "sfold": [sfold[s] for s in v.index], "v": v.values})
        m, lo, hi, t, gl, p = nb_and_boot(x, n1, n2, "two-sided", rng)
        n_perm = df[(df.config == c) & (df.protocol == "lnso10_sizematched")
                    & df.variant.str.fullmatch(r"draw\d+_perm\d+")].variant.nunique()
        rows.append({"decoder": NAMES[c], "n_subjects": len(x), "J": x.sfold.nunique(), "n1": n1, "n2": n2,
                     "n_perm": n_perm, "all_clips": d["ba_full"], "matched": d["ba_size"], "unseen": d["ba_unseen"],
                     "matched_perm": d["ba_size_perm"], "amount_pts": 100 * d["data_quantity"]["mean_diff"],
                     "novelty_pts": 100 * d["dstim_size"]["mean_diff"], "novelty_corr_pts": 100 * m,
                     "ci_low": 100 * lo, "ci_high": 100 * hi, "t": t, "df": gl, "p_raw": p,
                     "old_ci_low": 100 * d["dstim_size_corr"]["ci95"][0], "old_ci_high": 100 * d["dstim_size_corr"]["ci95"][1],
                     "old_p": d["dstim_size_corr"]["p"]})
    r = pd.DataFrame(rows)
    r.insert(r.columns.get_loc("p_raw") + 1, "p_holm", holm(r.p_raw.values))
    r.to_csv(Path(outdir) / "g1_sizematched_123.csv", index=False)
    print(r.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
