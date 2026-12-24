# Revisione 2026-12: esecuzioni e analisi richieste dal relatore

Commit di partenza: `b733aa627ec308bc868bcf80f55279253e5d2e77`.

Commit delle modifiche (riferimento per i risultati di R1-R5):
- `8e853b1`: codice delle varianti, code `R1`-`R5`, notebook `nbR1`-`nbR5`;
- `480f8af`: righe dei notebook in `README_KAGGLE.md`;
- `b5c7213`: analisi F1-F3 (`tools/revisione/`, CSV in questa cartella).

I notebook R1-R5 vanno eseguiti con `pianob-code` aggiornato almeno a `480f8af`; il codice registrato in ogni zip
(campo `version` delle righe) permette di verificarlo.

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
  leave-clip-out (`perm_jobs` ha come default il seed 0). Confermato da Francesco il 2026-12-22.
- F10 facoltativo (seed aggiuntivi per `rand8`/`rand4`): non incluso.
- Prova su dati sintetici: un job per ogni variante nuova (`zsubseen`, `zsubneutral` anche su `val2`,
  `noedge_nohigh`, `noart7`, `clip200`, `easeen`, `reve_base_w4`) completato. Test del repository: 81 superati;
  falliscono `test_hpo` (optuna non installato in questo ambiente) e `test_session03::test_hash_deterministic`
  (dipendenza mancante), indipendenti dalle modifiche.

## Analisi senza addestramento (F1, F2, F3)

Input: i 18 zip dei notebook A, B, C, D, E, F, G, H, I, K, L, T, U, V, W, X, Y, Z (ultima sessione di ciascuno),
caricati con `tools/aggregate.load_inputs` (stesso filtro dei job invalidati e degli duplicati dell'analisi finale).
Codice: `tools/revisione/f1_dieci_fold.py`, `tools/revisione/f2_f3.py`.

### F1. Dieci fold: t corretto di Nadeau e Bengio e versione a 103 soggetti

File: `f1_dieci_fold.csv` (una riga per stima e versione), `f1_quota_sopra_caso.csv`, `f1_differenza_minima.csv`.

- d_k = media sui soggetti di test del fold di soggetti k (ogni soggetto prima mediato sui 3 fold di clip e sui seed).
  t = mean(d) / sqrt((1/J + n2/n1) var(d)), gl = J - 1. n1 = 99.7 soggetti di training per fold (validazione esclusa),
  n2 = 12.3 di test (123) o 11.4 (103). Contro il caso unilaterale, confronti bilaterali.
- IC 95%: bootstrap gerarchico (fold, poi soggetti nel fold), 10 000 ricampionamenti, seed 20261222.
- **Versione 103**: senza i soggetti 81-100 (id 80-99) nella valutazione. Il fold di soggetti 7 (id 84-95) è
  interamente di validazione e sparisce: **J = 9, gl = 8**. Il training dei fold non cambia.
- **Famiglie di Holm**: l'analisi finale non applicava Holm a questi test (blocchi esplorativi). Ho usato come famiglia
  ogni blocco di `test_clip_nuove_e_paper.md`: contro il caso per task e condizione (5 decoder a 9 classi, 3 in val2,
  3 per ogni self-report), confronti appaiati sulle clip nuove (8 coppie), memorizzazione (2), guadagno emotivo (2).
- **Differenza minima rilevabile**: stessa definizione di `mde_paired` ((t_0.975 + t_0.80) x errore standard, potenza
  0.8), con l'errore standard di Nadeau e Bengio sulle differenze per fold, coppia TSception + EA tuned - DE su
  `lnso10`: SDD = (t_0.975,gl + t_0.80,gl) x sqrt((1/J + n2/n1) var(d_k)).

| Stima (clip nuove salvo indicazione) | Attuale | 123 soggetti, nuovo test | 103 soggetti |
|---|---|---|---|
| DE + z-score | 0.166, p 9e-19 | 0.166 [0.153, 0.179], p 3.7e-5 (Holm 1.5e-4) | 0.168 [0.153, 0.183], p 4.6e-5 |
| TSception + EA tuned | 0.145, p 1e-17 | 0.145 [0.137, 0.153], p 2.7e-5 | 0.146 [0.137, 0.155], p 2.5e-5 |
| REVE | 0.132, p 4e-10 | 0.132 [0.123, 0.142], p 0.0029 (Holm 0.0087) | 0.134 [0.124, 0.144], p 0.003 |
| CBraMod LoRA | 0.124, p 1e-4 | 0.124 [0.116, 0.132], p 0.0034 (Holm 0.0087) | 0.124 [0.115, 0.132], p 0.0074 |
| CBraMod | 0.116, p 0.048 | 0.116 [0.107, 0.126], **p 0.22** | 0.117 [0.106, 0.127], p 0.20 |
| Clip viste: DE + z / TSception / REVE / LoRA / CBraMod | 0.323 / 0.281 / 0.560 / 0.696 / 0.732 | uguali, tutti p < 2e-6 | 0.329 / 0.285 / 0.568 / 0.706 / 0.743 |
| DE + z - TSception | +2.1 [1.3, 2.9], p < 1e-5 | +2.1 [0.9, 3.3], p 0.014, **Holm 0.07** | +2.3 [1.0, 3.6], p 0.015, Holm 0.075 |
| DE + z - REVE | +3.4 [2.4, 4.3] | +3.3 [2.2, 4.5], p 1.3e-4, Holm 0.001 | +3.4 [2.2, 4.7], p 4.2e-4 |
| DE + z - CBraMod LoRA | +4.2 [3.2, 5.1] | +4.2 [2.7, 5.7], p 0.0014, Holm 0.0097 | +4.5 [2.8, 6.1], p 0.0014 |
| DE + z - CBraMod | +5.0 [4.0, 5.9] | +4.9 [3.3, 6.7], p 0.0014, Holm 0.0097 | +5.1 [3.3, 7.1], p 0.0022 |
| REVE - LoRA / TSception - REVE / REVE - CBraMod / CBraMod - LoRA | +0.8 / +1.3 / +1.6 / -0.8 | stessi valori, p 0.26 / 0.095 / 0.13 / 0.078, Holm 0.31 | +1.1 / +1.1 / +1.7 / -0.7, Holm 0.45 |
| Memorizzazione DE + z / TSception (punti) | 17.0 / 15.7 | 17.0 / 15.7 | 17.5 / 16.2 |
| Guadagno emotivo DE + z / TSception | 4.2 / 1.3 | 4.2 (p 1.6e-6) / 1.3 (p 0.031) | 4.3 (p 1.7e-5) / 1.2 (p 0.046) |
| Valenza binaria DE + z-score | 0.557 | 0.557 [0.540, 0.575], p 1.1e-4 | 0.558, p 3.4e-4 |
| Valenza riportata DE + z / TSception 10 s / CBraMod, viste e nuove | 0.561/0.518, 0.547/0.504, 0.626/0.519 | uguali; nuove: p 0.063 / 0.33 / 0.017 (Holm 0.13 / 0.33 / 0.05) | 0.564/0.518, 0.548/0.507, 0.632/0.519 |
| Arousal riportato, viste e nuove | 0.551/0.528, 0.530/0.517, 0.542/0.506 | uguali; nuove: p 0.013 / 0.11 / 0.25 (Holm 0.038 / 0.21 / 0.25) | 0.554/0.529, 0.532/0.519, 0.544/0.504 |
| Quota sopra il caso (nuove) | 83 / 85 / 72 / 60 / 54% | uguale | 84.5 / 84.5 / 75.7 / 59.2 / 55.3% |
| Differenza minima rilevabile | circa 1.5 punti | **2.2 punti** (definizione Wilcoxon: 1.49) | 2.4 punti (definizione Wilcoxon: 1.67) |

Le memorizzazioni a 10 fold usano 20 permutazioni per DE + z-score e 1 per TSception (seed 0).

### F2. Coorti di acquisizione

File: `f2_coorti.csv` (decoder, protocollo, condizione, coorte, n, media, IC bootstrap sui soggetti, Mann-Whitney
bilaterale, Holm sui decoder per protocollo e condizione). Condizione `gap` = viste - nuove per soggetto.

- Sulle clip viste e condivise la coorte 1-61 è sempre più accurata: da +4 punti (TSception) a +13 punti (CBraMod),
  tutti Holm < 1e-4. Il divario viste - nuove è maggiore nella coorte 1-61 per tutti i decoder (+3 a +13 punti).
- Sulle clip nuove le coorti non differiscono per CBraMod, LoRA e TSception (Holm 0.17-0.92); DE + z-score
  (+2.9 punti, Holm 0.011) e REVE (+1.6, Holm 0.019) sono un po' più alti nella coorte 1-61.

**Coorte da confermare.** I dati processed sono tutti a 250 Hz e nel codice non c'è la frequenza originale per
soggetto: la divisione 1-61 / 62-123 è quella del prompt e non è verificata. Le verifiche richieste valgono solo sotto
questa definizione: i soggetti 101-123 (id 100-122) sono tutti nella seconda coorte, il training dello split fisso
(id 0-79) ne ha 61 della prima e 19 della seconda. Una fonte secondaria descrive FACED come THU-EP (80 soggetti) più
43 nuovi: se le coorti seguissero questa divisione, F2 andrebbe ricalcolato (basta cambiare `COHORT_CUT`).

### F3. Seed, fold, permutazioni, variabilità tra seed

File: `f3_seed_permutazioni.csv`, una riga per configurazione x protocollo x task x variante x condizione (1939 righe;
le permutazioni di una stessa condizione sono raccolte in una riga con `n_perm`). Colonne: n seed ed elenco, n fold,
n permutazioni, n soggetti, BA media, deviazione standard tra seed (media per seed), prima e ultima data dei job.

- 434 righe senza data: 420 sono varianti BN-α calcolate dentro un altro job (la data è quella del job madre), 14
  vengono da righe salvate senza data e senza record del job corrispondente.
- Deviazione standard tra seed sullo split fisso (9 classi, clip condivise): CBraMod 0.003 (3 seed), CBraMod LoRA
  0.013 (3 seed), REVE 0.012 (10 seed). Massima osservata per questi modelli: 0.013.
- Da aggiornare dopo le esecuzioni R1-R5.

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

## Esecuzioni R1, R2, R3, R5 (R4 da rieseguire)

Zip: `results_nbR1_revisione_cpu_1`, `results_nbR2_revisione_reve_1`, `results_nbR3_revisione_eegnet10_1`,
`results_nbR5_revisione_permutazioni_1`, codice `480f8af`. Tutti i job delle quattro code completati (nessun fold
mancante). Analisi: `tools/revisione/r_runs.py`. Confronti appaiati: Wilcoxon sui 23 soggetti, t di Nadeau e Bengio sui
10 fold. R4 (F8 b-e, F10) ha 27 job self-report falliti (tabella dei voti assente, corretto in `e5510b7`): le sue
righe non sono usate qui.

### F4. Z-score non trasduttivo (`f4_zscore_non_trasduttivo.csv`)

| Variante | Protocollo, task | Clip nuove: attuale → nuova | Differenza, p |
|---|---|---|---|
| zsub_seen | split_fm_lco, 9 classi | 0.145 → 0.141 | −0.4 [−1.2, +0.4], p 0.22 |
| zsub_seen | lnso10_lco, 9 classi | 0.166 → 0.162 | −0.4 [−0.8, +0.1], p 0.21 |
| zsub_seen | lnso10_lco, valenza | 0.557 → 0.552 | −0.5, p 0.18 |
| zsub_neutral | split_fm_lco, 9 classi | 0.145 → 0.133 | −1.2, p 0.52 |
| zsub_neutral | lnso10_lco, 9 classi | 0.166 → 0.153 | −1.3 [−2.6, −0.1], p 0.10 |
| zsub_neutral | lnso10_lco, valenza | 0.557 → 0.538 | −2.0, p 0.046 |

Statistiche solo sulle clip viste: risultati invariati (clip viste identiche). Con la sola calibrazione neutra il calo
sulle clip viste è di 2.8-4.4 punti, sulle nuove di 1.2-2.0. EA stimata sulle clip viste (`easeen`, 3 seed):
TSception 10 s 0.143 → 0.142, EEGNet 0.115 → 0.115 sulle nuove (p 0.83 e 0.85). F4 (c) causale non eseguita.

### F5. Disgust ed EMG (`f5_disgust_emg.csv`)

Con 123 soggetti, clip nuove: recall di disgust 37.9% (base), 36.7% senza 30-45 Hz, 37.2% senza bordo, 35.8% con
entrambe; controlli con 8 canali casuali 36.8-39.2% (con e senza banda alta). Classi predette come disgust 9.5-11.5%
in tutte le varianti. Le 9 celle clip x finestra di disgust restano tutte sopra il caso in ogni variante (media
35.8-39.3%). BA sulle clip nuove: 0.166 base, 0.157 senza banda alta (p 0.14), 0.163 senza bordo (p 0.61), 0.153
con entrambe (p 0.038), controlli casuali senza banda alta 0.153-0.156 (p 0.04-0.06). **Il riconoscimento di disgust
non dipende dalla banda alta né dai canali di bordo**; togliere la banda alta costa circa 1 punto di BA in generale,
lo stesso con canali casuali. Con 23 soggetti l'andamento è lo stesso (recall 28.5-34.3%). La heatmap di base su
`split_fm_lco` manca (predizioni del job originale non salvate).

### F6. Permutazioni (`f6_permutazioni.csv`, `fig03_accuracy_decomposition`)

| Modello (leave-clip-out, 23 soggetti) | Permutazioni | BA viste permutate, media (sd tra permutazioni) | Memorizzazione: attuale → nuova | Guadagno emotivo |
|---|---|---|---|---|
| TSception 10 s | 2 → 10 | 0.230 (0.018) | 12.0 → 11.9 | +0.2 → +0.4 |
| EEGNet + EA | 2 → 10 | 0.512 (0.018) | 38.0 → 40.1 | +2.2 → +0.1 |
| TSception tuned | 5 → 10 | 0.251 (0.016) | 14.2 → 13.9 | −0.6 → −0.4 |
| DE + z-score | 100 | 0.241 (0.015) | 13.0 | +2.9 |
| CBraMod LoRA / REVE | 3 / 2 | 0.556 (0.012) / 0.452 (0.029) | 44.5 / 34.1 | +0.3 / −0.3 |

Parità di dati (permutati a parità di dati 2 → 10 per EEGNet, 5 → 10 per TSception tuned): novità corretta EEGNet
+1.1 → +0.2 [−1.3, +1.7] (p 0.94), TSception tuned −1.9 → −1.3 [−2.4, −0.2] (p 0.04). Il guadagno emotivo di EEGNet
(+2.2, p di Holm 0.045 nel test del 2026-12-14) non regge con 10 permutazioni (+0.1).

### F7. Artefatti (`f7_artefatti.csv`)

Senza i 7 soggetti (22 di test): clip condivise 0.234 → 0.246 (+1.1, p 0.025), viste +0.7 (p 0.04), nuove 0.147 →
0.145 (p 0.58). Clipping a ±200 µV: nessuna differenza (clip condivise +0.4, p 0.33; nuove −0.5, p 0.17).

### F8 (a). EEGNet + EA a 10 fold (`f8a_eegnet_dieci_fold.csv`)

Clip viste 0.623 [0.577, 0.670]; clip nuove 0.118 [0.110, 0.128], p 0.081 (non sopra il caso), 58% dei soggetti
sopra il caso. Memorizzazione 49.1 punti (una permutazione), guadagno emotivo +2.1 (p 0.028). Sulle nuove: DE + z
+4.7 (p 2e-4), TSception +2.7 (p 0.003), REVE +1.4 (p 0.034) sopra EEGNet; LoRA e CBraMod non diversi (p 0.39, 0.74).

### F9. REVE (`f9_reve.csv`, `fig04_slow_activity_highpass`, `fig09_protocol_ladder`)

- Soggetto visto (`split_fm_within`, 3 seed): 0.425 (sd tra seed 0.009), contro 0.420 con altri soggetti e clip
  condivise e 0.128 con clip nuove.
- Bande (3 seed, clip condivise; banda piena 0.420 su 10 seed): passa-alto 1 Hz 0.281 (−13.9), 2 Hz 0.238 (−18.3),
  4 Hz 0.204 (−21.6); solo 0-4 Hz 0.434 (+1.4); solo 0-30 Hz 0.412. Filtro applicato nello stesso punto delle bande
  esistenti (`adapter.trials(band=...)`).
- Finestra da 4 s (`reve_base_w4`): viste 0.289, nuove 0.116, contro 0.449 e 0.128 a 10 s.
- `fig09` include REVE; la versione con 3 seed e barre di variabilità attende R4 (F10). Le figure che dipendono da F1
  non sono state rigenerate.

### F3

`f3_seed_permutazioni.csv` aggiornato con R1, R2, R3, R5 (2022 righe); `f2_coorti.csv` include ora EEGNet a 10 fold.

## Seconda parte: G1 e G2

### G1. Tab. 6.7, 123 soggetti: novità corretta (`g1_sizematched_123.csv`, `tools/revisione/g1_sizematched_123.py`)

Definizione verificata: `dstim_size_corr` di `stim_decomposition` (blocco H3 di `tools/aggregate.py`) restituisce
−1.67 e −0.33. Fold di soggetti di `lnso10_sizematched` = fold // 3 (30 fold = 10 x 3 fold di clip); J = 10, gl 9,
n1 = 99.7, n2 = 12.3. Test bilaterale, Holm sui due decoder. Le sei stime puntuali coincidono con Tab. 6.7.
R5 non ha aggiunto permutazioni su `lnso10_sizematched`: una sola versione.

| Decoder | Permutazioni (a parità di dati) | Novità corretta: attuale → nuova | p: attuale → nuovo |
|---|---|---|---|
| DE + z-score | 20 | −1.7 [−2.5, −0.9] → −1.7 [−2.8, −0.5] | 1e-4 → 0.035 (Holm 0.071) |
| TSception tuned | 1 | −0.3 [−1.5, 0.8] → −0.3 [−2.3, 1.4] | 0.67 → 0.82 (Holm 0.82) |

Il p "attuale" ricalcolato con l'inferenza vecchia su questi dati è 1.7e-4 (in tesi 1e-4, dall'analisi del 30/11).

### G2. Fig. 6.2, pannello destro (`g2_fig01_valori.csv`, `figures/fig01_seen_vs_new_clips`)

Pannello destro con IC dal bootstrap gerarchico (stessa procedura e seed di F1, un generatore per stima), barre
asimmetriche; pannello sinistro invariato (t di Student). Gli IC delle clip nuove coincidono con `f1_dieci_fold.csv`;
quelli delle clip viste differiscono al più di 0.002 (variabilità Monte Carlo del bootstrap). EEGNet + EA aggiunto
(R3 completo). Clip viste: DE + z 0.323 [0.296, 0.351], TSception 0.281 [0.263, 0.298], EEGNet 0.623 [0.578, 0.669],
CBraMod 0.732 [0.682, 0.785], LoRA 0.696 [0.646, 0.748], REVE 0.560 [0.519, 0.602].

## Terza parte: H1-H4 (`tools/revisione/h_holm.py`)

### H3. Novità corretta, 23 soggetti, Holm sui cinque decoder (`h3_novita_23.csv`)

| Decoder | Permutazioni a parità di dati | Novità corretta (punti) | p Wilcoxon | p di Holm (5) |
|---|---|---|---|---|
| DE + z-score | 50 per estrazione, 2 estrazioni | −1.5 [−3.0, 0.0] | 0.11 | 0.33 |
| TSception tuned | 10 (prima 5) | −1.3 [−2.4, −0.2] | 0.042 | 0.17 |
| EEGNet + EA | 10 (prima 2) | +0.2 [−1.3, 1.7] | 0.94 | 0.94 |
| REVE | 2 | +0.6 [−1.3, 2.3] | 0.34 | 0.69 |
| CBraMod LoRA | 2 | +2.2 [0.8, 3.7] | 0.0060 | **0.030** |

**Origine dei p in tesi.**
- 0.008 contro 0.006 (CBraMod LoRA). Stesso test di Wilcoxon bilaterale su gli stessi 23 valori, ma `primary_hypotheses`
  (ipotesi H3 di `ipotesi_primarie.json`) lo applica ai valori per soggetto arrotondati a 4 decimali da
  `stim_decomposition` (`np.round(x, 4)`): l'arrotondamento crea pareggi e scipy passa dalla distribuzione esatta
  all'approssimazione normale (p 0.0078). La scomposizione di `risultati.md` usa i valori non arrotondati (p 0.0060,
  esatto). Il valore corretto è 0.0060.
- "Holm p = 0.022" non viene da cinque decoder: è la correzione di Holm sulla famiglia delle ipotesi primarie H1-H4
  (p 0.212, 4.8e-7, 0.0078, 0.0075). Ordinati: H2 x 4, H4 x 3 = 0.0224, H3 x 2 = 0.0156, che per la monotonia di Holm
  diventa 0.0224. Quindi 0.022 è il p corretto di H4 ereditato da H3.
- Con Holm sui cinque decoder e i p esatti, CBraMod LoRA resta l'unico significativo (Holm 0.030).

### H2. Guadagno emotivo, 23 soggetti, 10 permutazioni (`h2_guadagno_23.csv`)

Stesso test del 14 dicembre (Wilcoxon unilaterale > 0, Holm sui sei decoder di Fig. 6.4).

| Decoder | Permutazioni | Guadagno (punti) | p | p di Holm: 14/12 → nuovo |
|---|---|---|---|---|
| DE + z-score | 100 | +2.9 [1.5, 4.3] | 0.0017 | 0.010 → 0.010 |
| EEGNet + EA | 10 | +0.1 [−1.2, 1.3] | 0.31 | 0.045 → 1 |
| TSception 10 s | 10 | +0.4 | 0.23 | 1 → 1 |
| TSception tuned | 10 | −0.4 | 0.90 | 1 → 1 |
| CBraMod LoRA | 3 | +0.3 | 0.34 | 1 → 1 |
| REVE | 2 | −0.3 | 0.53 | 1 → 1 |

### H1. Famiglie di Holm a 10 fold con EEGNet (`h1_dieci_fold_eegnet.csv`)

Famiglie: 6 decoder contro il caso (clip viste e nuove, separate), 13 coppie appaiate sulle clip nuove (le 8 di F1 più
EEGNet contro gli altri 5), memorizzazione e guadagno emotivo a 3 decoder (EEGNet: una permutazione, seed 3407).

| Stima | 123 soggetti: p (Holm) | 103 soggetti: p (Holm) |
|---|---|---|
| Nuove contro il caso: DE + z / TSception / REVE / LoRA | Holm 2e-4 / 2e-4 / 0.012 / 0.012 | 2e-4 / 2e-4 / 0.012 / 0.022 |
| Nuove contro il caso: CBraMod / EEGNet | 0.22 / 0.16 | 0.23 / 0.23 |
| DE + z − TSception / − REVE / − LoRA / − CBraMod | 0.11 / 0.002 / 0.015 / 0.015 | 0.10 / 0.005 / 0.016 / 0.022 |
| DE + z − EEGNet / TSception − EEGNet / REVE − EEGNet | 0.002 / **0.029** / 0.24 | 0.003 / **0.059** / 0.098 |
| TSception − REVE, REVE − LoRA, REVE − CBraMod, CBraMod − LoRA, LoRA − EEGNet, CBraMod − EEGNet | tutte ≥ 0.47 | tutte ≥ 0.67 |
| Memorizzazione DE + z / TSception / EEGNet | 17.0 / 15.7 / 49.1 punti, Holm ≤ 4e-7 | 17.5 / 16.2 / 50.1 |
| Guadagno DE + z / TSception / EEGNet | 4.2 (5e-6) / 1.3 (**0.056**) / 2.1 (**0.056**) | 4.3 (5e-5) / 1.2 (**0.046**) / 2.5 (**0.027**) |

Con EEGNet nelle famiglie le conclusioni principali sono uguali a 123 e 103 soggetti. Cambiano tre confronti al limite
di 0.05: TSception − EEGNet (significativo a 123, non a 103) e il guadagno emotivo di TSception ed EEGNet (non
significativi a 123, significativi a 103). La frase "a 103 soggetti stesse conclusioni" va limitata a questi casi.
Rispetto a F1 (famiglie a 5 decoder e 8 coppie), il guadagno di TSception passa da Holm 0.031 a 0.056 e DE + z −
TSception da 0.07 a 0.11.

### H4. Fig. 6.3 con EEGNet (`figures/fig05_*_clips_per_subject`)

EEGNet + EA aggiunto dopo TSception. Clip nuove: 58% dei soggetti sopra il caso (le altre quote invariate: 83, 85,
72, 60, 54%); clip viste: 100%.

## R4: F8 (b-e) e F10 (`f8_f10_r4.csv`, `tools/revisione/r4_runs.py`)

Zip `results_nbR4_revisione_eegnet_2` (codice `408d5cf`, tabella dei voti costruita dal passo 0 automatico): 96 job
su 96. Test: Wilcoxon sui 23 soggetti di test, Holm per blocco.

### F8 (b) Canali, EEGNet + EA (Tab. 6.8, clip condivise, 3 seed; controlli: 3 estrazioni, un seed ciascuna)

| Canali e banda | BA | Differenza, p (Holm) |
|---|---|---|
| Tutti, banda piena | 0.455 | |
| Senza gli 8 di bordo | 0.438 | −1.7 punti, p 0.008 (0.033) |
| Senza 8 casuali | 0.461 | +0.5, p 0.48 |
| Tutti, 4-30 Hz | 0.299 | −15.6, p < 1e-4 |
| 4-30 Hz senza bordo | 0.274 | −2.5 rispetto a 4-30 Hz, p 0.013 |
| 4-30 Hz senza 8 casuali | 0.309 | +1.0, p 0.23 |
| Effetto del bordo a 4-30 Hz (casuali − bordo) | | +3.5 [2.0, 5.1], p 0.001 (Holm 0.005) |

Come per CBraMod LoRA, il bordo pesa poco a banda piena e un poco di più a 4-30 Hz; la caduta vera viene dal togliere
l'attività sotto 4 Hz (−15.6 punti).

### F8 (c) Finestra da 4 s (Tab. 6.9)

EEGNet + EA 4 s: viste 0.309 (contro 0.513 a 10 s, −20.4 punti), nuove 0.113 (contro 0.115, p 0.44; contro il caso
p 0.43).

### F8 (d) Valenza binaria (Tab. 6.11)

Viste 0.699, nuove 0.541 (+4.1 sul caso, p 1e-4, Holm 7e-4). Sulle nuove non differisce da DE + z-score (0.547),
CBraMod (0.549) o REVE (0.545) (p ≥ 0.45); supera TSception tuned di 2.6 punti (p 0.033, Holm 0.13).

### F8 (e) Self-report (Tab. 6.12)

Valenza riportata 0.552 / 0.497, arousal 0.534 / 0.492, emozione più votata 0.272 / 0.133 (viste / nuove). Sopra il
caso solo sulle clip viste; sulle nuove p 0.66, 0.78, 0.14.

### F10 Seed aggiuntivi (deviazione standard tra seed)

| Esperimento | Seed | BA | sd tra seed |
|---|---|---|---|
| Soggetto visto: EEGNet + EA | 0, 1, 2 | 0.453 | 0.013 |
| Soggetto visto: TSception 10 s | 0, 1, 2 | 0.296 | 0.011 |
| Soggetto visto: CBraMod | 3407, 1, 2 | 0.563 | 0.012 |
| Soggetto visto: REVE (F9) | 0, 1, 2 | 0.425 | 0.009 |
| CBraMod 4 s, viste / nuove | 3407, 1, 2 | 0.364 / 0.108 | 0.001 / 0.002 |
| TSception 4 s, viste / nuove | 0, 1, 2 | 0.204 / 0.131 | 0.012 / 0.004 |
| TSception 2 s, viste / nuove | 0, 1, 2 | 0.185 / 0.128 | 0.012 / 0.005 |

Valori rispetto al seed singolo: soggetto visto EEGNet 0.457 → 0.453, TSception 0.308 → 0.296, CBraMod 0.573 → 0.563;
finestre CBraMod 4 s 0.362 / 0.110 → 0.364 / 0.108, TSception 4 s 0.214 / 0.135 → 0.204 / 0.131, 2 s 0.195 / 0.130
→ 0.185 / 0.128. Scala dei protocolli: aver visto il soggetto vale 0.5 punti per CBraMod (prima 1.5), −0.2 per EEGNet
(prima +0.2), +0.5 per REVE.

### Figure

`fig09_protocol_ladder` (media su 3 seed, barre al 95% sui soggetti) e `fig13_window_length` (3 seed) rigenerate;
INDEX aggiornato. `f3_seed_permutazioni.csv` ora comprende tutte le code R1-R5 (2068 righe).
