# %% [markdown]
# # Piano B — Notebook R3: revisione, EEGNet a 10 fold e REVE a 4 s (F8 a, F9 c)
#
# Coda `R3` (66 job: circa 26 ore-GPU, 13 ore con 2 GPU, due sessioni). EEGNet + EA (ricetta originale) sul
# leave-clip-out a 10 fold, seed 3407, più una permutazione; REVE con finestre da 4 s (seed 1 e 2).
#
# **Impostazioni:** Accelerator **GPU T4 x2**, **Internet ON**, Kaggle Secret `HF_TOKEN`. Input: `pianob-faced-data` (con i pesi di CBraMod), `pianob-code` (+ dalla seconda
# sessione l'output della sessione precedente di questo notebook).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbR3_revisione_eegnet10"   # la ripresa usa solo gli output di questo notebook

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
nb_helpers.run_queue("R3", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("R3")

# %%
nb_helpers.finish(ACCOUNT)
