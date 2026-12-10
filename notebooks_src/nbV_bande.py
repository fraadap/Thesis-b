# %% [markdown]
# # Piano B — Notebook V: dati mancanti delle figure 4, 8 e 10
#
# Coda `V` (27 job su split FM, 3 seed; circa 3-4 ore con 2 GPU, una sessione):
# - figura 4: EEGNet + allineamento euclideo solo 0-30 Hz, TSception + allineamento euclideo solo 0-4 Hz,
#   passa-alto a 1 e 2 Hz per EEGNet e TSception (18 job brevi);
# - figura 8: REVE con allineamento euclideo e con z-score per soggetto (6 job);
# - figura 10: REVE sul riconoscimento della clip fra 28 (3 job).
#
# **Impostazioni:** Accelerator **GPU T4 x2**, **Internet ON**, Kaggle Secret `HF_TOKEN`. Input:
# `pianob-faced-data`, `pianob-code` (+ per riprendere l'output della sessione precedente di V).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbV_bande"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
# Pesi REVE: token dal Kaggle Secret, revisione risolta e annotata (fissabile con PIANOB_REVE_REVISION)
from pianob.models.reve import weights as reve_weights
if SYNTHETIC:
    print("sintetico: niente download, pesi casuali")
else:
    HF_TOKEN = None                       # il token serve solo se il repo dei pesi è ad accesso controllato
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print(f"Secret HF_TOKEN non disponibile ({e!r}): provo il download senza token")
    try:
        REVE_INFO = reve_weights.download(HF_TOKEN)
    except Exception as e:
        raise RuntimeError("Download dei pesi REVE fallito. Se l'errore è 401/403 il repo richiede di accettare "
                           "le condizioni d'uso su huggingface.co e il Secret HF_TOKEN (README_KAGGLE.md, C2); "
                           "controlla anche che Internet sia attivo.") from e
    print({k: v for k, v in REVE_INFO.items() if k != "config"})

# %%
# Controlli obbligatori (Appendice R §R10): conteggi, forme, parametri allenabili, strict, niente NaN
import torch
from pianob.data.adapters import FacedAdapter
from pianob.models.reve.checks import preflight
PREFLIGHT = preflight(FacedAdapter(synthetic=SYNTHETIC).load(), device="cuda" if torch.cuda.is_available() else "cpu",
                      require_weights=not SYNTHETIC)

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("V", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("V")

# %%
nb_helpers.finish(ACCOUNT)
