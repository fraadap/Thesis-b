# %% [markdown]
# # Piano B — Notebook V: bande mancanti della figura 4
#
# Coda `V` (6 job brevi, split FM, 3 seed): EEGNet + allineamento euclideo con solo 0-30 Hz e TSception + allineamento
# euclideo con solo 0-4 Hz, per completare il pannello delle bande della figura 4.
#
# Impostazioni: Accelerator **GPU T4 x2**, Internet off. Input: `pianob-faced-data`, `pianob-code`.

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbV_bande"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("V", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("V")

# %%
nb_helpers.finish(ACCOUNT)
