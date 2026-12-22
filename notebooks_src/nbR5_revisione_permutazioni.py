# %% [markdown]
# # Piano B — Notebook R5: revisione, permutazioni aggiuntive (F6) ed EA sulle clip viste
#
# Coda `R5` (120 job: circa 24 ore-GPU, 12 ore con 2 GPU, una o due sessioni). Permutazioni 2-9 di TSception (10 s)
# ed EEGNet + EA, 5-9 di TSception tuned, sul leave-clip-out e a parità di dati; TSception ed EEGNet con la matrice
# EA dei soggetti di test stimata solo sulle clip viste (`easeen`).
#
# **Impostazioni:** Accelerator **GPU T4 x2**, Internet off. Input: `pianob-faced-data` (con i pesi di CBraMod), `pianob-code` (+ dalla seconda
# sessione l'output della sessione precedente di questo notebook).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbR5_revisione_permutazioni"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("R5", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("R5")

# %%
nb_helpers.finish(ACCOUNT)
