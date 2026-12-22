# %% [markdown]
# # Piano B — Notebook R1: revisione, DE + z-score (F4, F5, F7)
#
# Coda `R1` (431 job brevi su CPU, circa 2 min ciascuno, 14 ore: due sessioni). F4: z-score per soggetto stimato solo sulle
# clip viste (`zsubseen`) o solo sulle clip neutre del training (`zsubneutral`). F5: senza 30-45 Hz (`nohigh`), senza
# canali di bordo (`noedge`), entrambe, e i controlli con 8 canali casuali. F7: senza i 7 soggetti con artefatti
# (`noart7`) e con clipping a ±200 µV (`clip200`).
#
# **Impostazioni:** Accelerator **None (CPU)**, Internet off. Input: `pianob-faced-data` (con i pesi di CBraMod), `pianob-code` (+ dalla seconda
# sessione l'output della sessione precedente di questo notebook).

# %%
import os
os.environ["PIANOB_ACCOUNT"] = "nbR1_revisione_cpu"   # la ripresa usa solo gli output di questo notebook

# %% INCLUDE _setup_cell.py

# %%
ACCOUNT = os.environ["PIANOB_ACCOUNT"]
nb_helpers.run_queue("R1", gpus="auto", synthetic=SYNTHETIC)
nb_helpers.queue_status("R1")

# %%
nb_helpers.finish(ACCOUNT)
