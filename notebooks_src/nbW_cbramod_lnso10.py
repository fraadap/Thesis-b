# %% [markdown]
# # Piano B — Notebook W: CBraMod (ricetta ufficiale) con 123 soggetti
#
# Coda `W` (30 job, circa 20 min ciascuno, una sessione con 2 GPU): CBraMod fine-tuned con la ricetta ufficiale sul
# leave-clip-out a 10 fold di soggetti (`lnso10_lco`), seed 3407. Completa il confronto sulle clip nuove con tutti i
# 123 soggetti (finora c'era solo CBraMod LoRA).
#
# Impostazioni: Accelerator **GPU T4 x2**, Internet off. Input: `pianob-faced-data` (con i pesi di CBraMod),
# `pianob-code` (+ per riprendere l'output della sessione precedente di W).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbW_cbramod_lnso10"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.weights_check()
nb_helpers.run_queue("W", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("W")

# %%
nb_helpers.finish(ACCOUNT)
