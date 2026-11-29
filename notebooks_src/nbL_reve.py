# %% [markdown]
# # Piano B — Notebook L: REVE-Base, seconda metà della coda (in parallelo al notebook G)
#
# Coda `L` (57 job, circa 45 ore di GPU), separata dal notebook G per farla girare su un secondo account:
# 1. valenza binaria (positivo contro negativo) di REVE e di CBraMod (ricetta ufficiale), split FM e leave-clip-out;
# 2. canali: bordo, metà frontale e temporale, estrazioni casuali, anche a 4-30 Hz;
# 3. REVE con LoRA di rango 16 (opzionale).
# La ricetta REVE è quella scelta in validation nel notebook G (dropout dello YAML), registrata anche nel codice:
# L non ha bisogno dello stato di G. Prima sessione: input solo dati e codice (opzionale: l'output di G, i job già
# completati lì non si ripetono). Sessioni successive: l'output della sessione precedente di L.
#
# **Impostazioni:** Accelerator **GPU T4 x2**, **Internet ON** (serve per scaricare i pesi), Kaggle Secret
# `HF_TOKEN` (token Hugging Face dell'account che ha accettato le condizioni di `brain-bzh/reve-base`).
# Input: `pianob-faced-data` (con i pesi di CBraMod), `pianob-code` (+ l'output della sessione precedente di L).
#
# I pesi si scaricano in /tmp (fuori dagli output della sessione): non vanno ridistribuiti.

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
ACCOUNT = "nbL_reve"
nb_helpers.weights_check()
nb_helpers.run_queue("L", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("L")

# %%
nb_helpers.finish(ACCOUNT)
