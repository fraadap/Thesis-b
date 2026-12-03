# %% [markdown]
# # Piano B — Notebook Y: valenza binaria con 123 soggetti
#
# Coda `Y` (60 job): valenza binaria (neutre escluse) sul leave-clip-out con 10 fold di soggetti, 1 seed:
# DE senza z-score (30 job, CPU) e TSception + EA (30 job, GPU, circa 7 min ciascuno). Una sessione.
#
# **Impostazioni:** Accelerator **GPU T4 x2**, Internet off. Input: `pianob-faced-data`, `pianob-code`.

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbY_valenza_lnso10"

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("Y", gpus="auto", synthetic=SYNTHETIC, cpu_workers=2)
nb_helpers.queue_status("Y")

# %%
nb_helpers.finish(ACCOUNT)
