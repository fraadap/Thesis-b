# %% [markdown]
# # Piano B — Notebook Z: DE + z-score sulla valenza binaria con clip condivise
#
# Coda `Z` (1 job, pochi minuti, solo CPU): `de_asym_lr_zsub` su split FM, task `val2`.
#
# **Impostazioni:** Accelerator None (CPU), Internet off. Input: `pianob-faced-data`, `pianob-code`.

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbZ_valenza_de"

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("Z", gpus="none", synthetic=SYNTHETIC)
nb_helpers.queue_status("Z")

# %%
nb_helpers.finish(ACCOUNT)
