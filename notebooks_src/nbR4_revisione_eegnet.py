# %% [markdown]
# # Piano B — Notebook R4: revisione, EEGNet nelle prove mancanti e seed aggiuntivi (F8 b-e, F10)
#
# Coda `R4` (96 job: circa 24 ore-GPU, 12 ore con 2 GPU, una o due sessioni). EEGNet + EA: ablazione dei canali,
# finestra da 4 s, valenza binaria, self-report. Seed 1 e 2 per il soggetto visto (EEGNet, TSception, CBraMod) e per
# le finestre corte (CBraMod 4 s, TSception 4 e 2 s).
#
# **Impostazioni:** Accelerator **GPU T4 x2**, Internet off. Input: `pianob-faced-data` (con i pesi di CBraMod), `pianob-code` (+ dalla seconda
# sessione l'output della sessione precedente di questo notebook).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbR4_revisione_eegnet"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
# Tabella dei voti (passo 0 della Sessione 03): serve ai job self-report di EEGNet (sr_val_bin, sr_aro_bin, sr_argmax8)
from pianob.selfreport import table as ST
META = ST.run_step0(synthetic=SYNTHETIC)

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("R4", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("R4")

# %%
nb_helpers.finish(ACCOUNT)
