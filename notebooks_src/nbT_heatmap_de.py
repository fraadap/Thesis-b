# %% [markdown]
# # Piano B — Notebook T: predizioni per finestra di DE + z-score (heatmap)
#
# Coda `T` (30 job su CPU, circa 2 min ciascuno, una sessione): DE + z-score sul leave-clip-out con 123 soggetti,
# rieseguito per salvare le predizioni per finestra (`artifacts/preds`), che servono alla heatmap clip x finestra.
# Stessi job e stessi risultati della coda D (modello deterministico).
#
# Impostazioni: Accelerator **None (CPU)**, Internet off. Input: `pianob-faced-data`, `pianob-code`.

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbT_heatmap_de"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("T", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("T")

# %%
nb_helpers.finish(ACCOUNT)
