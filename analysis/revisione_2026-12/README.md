# Revisione 2026-12: esecuzioni e analisi richieste dal relatore

Commit di partenza: `b733aa627ec308bc868bcf80f55279253e5d2e77` (modifiche non ancora committate).

## File di codice modificati o aggiunti

- `pianob/experiments/jobs.py`: opzioni di job nuove, attive solo se presenti in `overrides` (i job esistenti non cambiano):
  - `zsub_fit` = `seen` | `neutral` (F4): statistiche dello z-score per soggetto solo sulle clip viste del fold
    (soggetti di test) oppure solo sulle clip neutre presenti nel training del fold (tutti i soggetti);
  - `drop_bands` (F5): indici di banda tolti dalle feature DE, DASM e RASM (4 = 30-45 Hz);
  - `clip_uv` (F7): ampiezza tagliata a ±clip_uv µV per canale prima delle feature (cache separata);
  - `exclude_subjects` (F7): soggetti tolti prima della costruzione dello split;
  - `ea_fit` = `seen` (F4, EA): matrice EA dei soggetti di test stimata solo sulle clip di training del fold.
- `pianob/experiments/registry.py`: configurazione `reve_base_w4` (come `reve_base`, `window_s=4`).
- `pianob/experiments/queue.py`: code `R1`-`R5`; `reve_base_w4` aggiunta alle configurazioni a cui si applica
  la ricetta REVE scelta in validation.
- `queues/R1.json`-`R5.json`, `notebooks_src/nbR*.py`, `notebooks/nbR*.ipynb`.

Ogni variante ha un job_id distinto (suffisso di variante `zsubseen`, `zsubneutral`, `nohigh`, `noedge`,
`rand8dK`, `noart7`, `clip200`, `easeen`, oppure configurazione `reve_base_w4`); nessun job_id coincide con
quelli delle code esistenti (verificato su tutte le code in `queues/`).

## Notebook e stima del calcolo

Stime da tempi osservati: REVE circa 80 min per job su una T4 (notebook U: 72-85), reti compatte 12-14 min
(notebook V e U), EEGNet a 10 fold 20 min (stimato come CBraMod nel notebook W, non misurato), DE circa 2 min su CPU.

| Notebook | Coda | Contenuto | Job | Ore-GPU (CPU per R1) | Ore con T4 x2 |
|---|---|---|---|---|---|
| nbR1_revisione_cpu | R1 | F4 (a, b), F5, F7 | 431 | 14 (CPU) | 14, due sessioni |
| nbR2_revisione_reve | R2 | F9 (a, b), F9 (c) seed 0 | 21 | 27 | circa 14 |
| nbR3_revisione_eegnet10 | R3 | F8 (a) con permutazione, F9 (c) seed 1-2 | 66 | 26 | circa 13 |
| nbR4_revisione_eegnet | R4 | F8 (b-e), F10 | 96 | 24 | circa 12 |
| nbR5_revisione_permutazioni | R5 | F6, F4 facoltativo con EA | 120 | 24 | circa 12 |

Totale GPU: circa 100 ore-GPU, circa 50 ore con T4 x2. R2 e R3 richiedono Internet e il Secret `HF_TOKEN` (pesi
REVE in /tmp, non versionati).

## Deviazioni dalle specifiche

- F6 gira su GPU (R5), non su CPU: le reti compatte su CPU richiederebbero diversi giorni.
- F4 (c), variante causale sulle prime 8 clip: non implementata (facoltativa).
- F8 (a): la permutazione a 10 fold usa il seed 3407 dell'addestramento, come i permutati esistenti di EEGNet sul
  leave-clip-out; `perm_jobs` ha come default il seed 0. Da confermare.
- F10 facoltativo (seed aggiuntivi per `rand8`/`rand4`): non incluso.
- Prova su dati sintetici: un job per ogni variante nuova (`zsubseen`, `zsubneutral` anche su `val2`,
  `noedge_nohigh`, `noart7`, `clip200`, `easeen`, `reve_base_w4`) completato. Test del repository: 81 superati;
  falliscono `test_hpo` (optuna non installato in questo ambiente) e `test_session03::test_hash_deterministic`
  (dipendenza mancante), indipendenti dalle modifiche.

## Analisi senza addestramento (F1, F2, F3): non ancora calcolate

Servono i risultati per soggetto, che stanno solo negli zip dei notebook. In questo ambiente sono disponibili solo gli
zip di V, U e T; gli altri vanno ricaricati. Nessun numero di F1-F3 è stato stimato.

## Piccole richieste di dati

1. **Coppie DASM/RASM** (`EEG_SYMMETRIC_PAIRS`): 13 coppie: Fp1-Fp2, F7-F8, F3-F4, FC5-FC6, FC1-FC2, T7-T8, C3-C4,
   CP5-CP6, CP1-CP2, P7-P8, P3-P4, PO3-PO4, O1-O2 (i mastoidi A1-A2 sono esclusi).
2. **Soggetti con ampiezze oltre 2000 µV** (STATO §11, numerazione dei file, da 0): sub003, sub004, sub023, sub030,
   sub056, sub064 (training dello split fisso), sub120 (test); nessuno in validation. Il criterio è il massimo
   assoluto dell'ampiezza nei dati processed oltre 2000 µV; lo script che lo ha calcolato non è nel repository,
   quindi l'elenco viene dallo STATO e non è ricalcolato qui. Nello split fisso senza questi soggetti restano 74 di
   training, 20 di validation e 22 di test.
3. **`sr_val_bintr`**: esiste, solo su `split_fm_lco` (23 soggetti), per DE + z-score e TSception (10 s):

| Decoder | sr_val_bin viste / nuove | sr_val_bintr viste / nuove |
|---|---|---|
| DE + z-score | 0.545 / 0.522 | 0.542 / 0.519 |
| TSception + EA (10 s) | 0.528 / 0.510 | 0.528 / 0.520 |

## Coorte di acquisizione (F2): da confermare

Nel codice e nei metadati non c'è la frequenza di campionamento originale per soggetto: i dati processed sono tutti a
250 Hz. La divisione 1-61 / 62-123 del prompt (1-based) non si può confermare da qui. Se vale, in numerazione da 0 i
soggetti di test 100-122 sono tutti nella seconda coorte e il training dello split fisso (0-79) ne contiene 61 della
prima e 19 della seconda.
