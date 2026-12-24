# Stato del Piano B

Ultimo aggiornamento: 2026-12-23. Code A–L completate (I 147/147), X, Y, Z, W, V, U, T completati. **Revisione del relatore (2026-12)**: §15; i valori della §15 prevalgono sulle sezioni 1–9 dove le contraddicono (inferenza a 10 fold, permutazioni di TSception ed EEGNet).

**Come usare questo file per scrivere la tesi.**
- Le sezioni 1–9 riportano **solo valori definitivi**, tutti da file in `analysis/finale_2026-11-30/` (stessi input,
  aggregatore del 2026-11-30): BA, seed e soggetti da `tabella_principale.csv`; ipotesi H da `ipotesi_primarie.json`;
  ipotesi S, scomposizioni, memorizzazione, confronti appaiati, sonde, Gate R e bande da `risultati.md`; test delle
  clip nuove contro il caso, appaiati sulle clip nuove e metriche dei gate da `test_clip_nuove_e_paper.md`; voti da
  `selfreport/`; rianalisi H2 da `analysis/reanalysis_h2_2026-11-29.json`; correlazione r = −0.67 e numeri delle
  figure da `figures/index.json`. I valori delle prime sessioni (log-power, reti senza allineamento,
  BN-α e n0 scelto, recall per classe dell'EMG, Optuna) sono ricalcolati nella sezione «Valori delle prime sessioni»
  dello stesso `test_clip_nuove_e_paper.md`. Nota: per la ricetta a due fasi
  di CBraMod la configurazione usata è il trial 21 della riselezione (§7.4, riga 25 del registro); il file
  `pianob/hpo/best/cbramod_twophase.json` registra il miglior trial di Optuna (27), poi scartato.
- La sezione 10 elenca i **valori di passaggio superati** (stime provvisorie, run invalidate, ricette poi cambiate):
  non vanno citati come risultati.
- La sezione 13 raccoglie i dettagli di implementazione per il capitolo sui metodi.
- Il registro delle sessioni (sezione 14) è la cronologia: i numeri lì sono istantanee del momento; dove un valore è
  stato superato c'è la nota «→ definitivo».
- Convenzioni: BA = balanced accuracy a livello di finestra da 10 s, media per soggetto; «trial» = predizione
  mediata sulle finestre della clip; caso = 1/9 = 0.111 (9 classi), 0.5 (binario), 1/8 = 0.125 (emozione votata),
  1/28 = 0.036 (identità della clip). IC = intervallo al 95% (bootstrap sui soggetti). p = Wilcoxon appaiato per
  soggetto (bilaterale, salvo «unilaterale»). «Punti» = punti percentuali di BA. Salvo indicazione, 23 soggetti di
  test (split FM); «123 soggetti» = 10 fold sui soggetti.

---

## 1. Obiettivo e perimetro

Benchmark del riconoscimento delle emozioni da EEG su **FACED** (123 soggetti, 28 clip video, 9 categorie: 8
emozioni discrete con 3 clip ciascuna + 4 clip neutre) con **hold-out congiunto di soggetti e stimoli**: i modelli si
valutano su soggetti mai visti, sia con le clip condivise con il training (protocollo standard della letteratura) sia
con clip mai viste (leave-clip-out, metodo di Xu & Plataniotis, che non valutano i foundation model).

Domande:
1. Quanto dell'accuratezza riportata su FACED è emozione e quanto è **memorizzazione dello stimolo** (riconoscere la
   clip)?
2. I **foundation model** (CBraMod, REVE-Base) generalizzano a stimoli nuovi meglio di feature classiche e reti
   compatte?
3. Ruolo di **pretraining**, **allineamento per soggetto** (Euclidean alignment, z-score, BN-α) e **artefatti**
   (EMG, attività lenta).
4. (Sessione 03) Usando come label i **voti del soggetto** dopo ogni clip, l'EEG porta informazione sull'affetto
   individuale oltre alla media della clip?

Perimetro: solo FACED. MUSIN-G, NMED-T, EREMUS e SEED sono un'eventuale espansione successiva (nel codice restano
solo come stub dormienti: `DatasetAdapter`, `stimulus_holdout_plans`). Idee archiviate in `IDEE_ARCHIVIATE.md`.

**Risposta in breve (risultati definitivi):**
- Con le clip condivise i modelli più accurati (CBraMod 0.558, EEGNet originale + EA 0.455, REVE 0.420) riconoscono
  soprattutto **la clip**: la loro accuratezza emotiva coincide con quella di identificazione della clip
  (CBraMod 0.588 emozione sulle clip viste contro 0.598 clip su 28), e con label permutate a livello di clip restano
  quasi uguali (memorizzazione 34–45 punti sopra il caso, guadagno emotivo oltre la memoria ≤ 3 punti).
- **Sulle clip nuove la classifica si rovescia**: CBraMod 0.111 (al caso), EEGNet + EA 0.115, REVE 0.128,
  TSception 0.130–0.143, DE + z-score 0.145; con 123 soggetti DE + z-score 0.166 > TSception 0.145 > CBraMod LoRA
  0.124. Correlazione tra modelli fra accuratezza con clip condivise e su clip nuove r = −0.67.
- L'impronta della clip è **attività lentissima (sotto 1–4 Hz)**: CBraMod con solo 0–4 Hz 0.576, con passa-alto
  4 Hz 0.177; non è EMG (passa-basso 30 Hz: nessuna perdita).
- **Pretraining**: nessun vantaggio significativo né con clip condivise (H1 +0.8) né sulle clip nuove (S1 −1.2).
  **Allineamento**: aiuta molto le reti compatte (EEGNet +19.8, TSception +8.4) e danneggia CBraMod (EA −16.0).
- **REVE**: non riproduce il paper (0.418 contro 0.5646, stessa metrica); sulle clip nuove è l'unico foundation model
  sopra il caso a 9 classi (+1.65 punti, p Holm 0.046; +1.5 su CBraMod LoRA, p 0.04), ma resta sotto le feature DE.
- **Valenza binaria sulle clip nuove**: DE + z-score 0.547, REVE 0.545, CBraMod 0.549, tutti circa 5 punti sopra il
  caso e senza differenze tra loro.
- **Voti dei soggetti**: le label di categoria generalizzano meglio dei voti; una piccola componente individuale
  dell'arousal (r ≈ 0.04–0.05) solo con DE + z-score su 123 soggetti; nessuna per la valenza.

---

## 2. Stato dei lavori

| Notebook | Contenuto | Job | Stato |
|---|---|---|---|
| A | baseline su feature, TSception, EEGNet (Optuna), allineamento, BN-α, EMG, scomposizione, valenza binaria | 208 + 58 | ✅ |
| B | CBraMod: Gate 1, da zero (diagnostica e H1), Optuna LoRA, bande, bordo | tutte le riprese | ✅ |
| C | CBraMod ufficiale e LoRA su leave-clip-out, parità di dati, EA/z-score, EMG, sonda | 88 + 15 | ✅ |
| D | 10 fold sui 123 soggetti (`lnso10`, `lnso10_lco`, `lnso10_sizematched`) | 360 | ✅ |
| E | EEGNet e TSception con la metodologia originale (finestre da 10 s), bande, permutati | 33 + 57 + 15 + 6 | ✅ |
| F | CBraMod a due fasi (LP poi FT): Optuna, riselezione, Parte A, Parte B (pretraining su clip nuove) | 50 + 43 | ✅ |
| G + L | REVE-Base: Gate R, diagnosi della ricetta, tutti i protocolli, bande, canali, LoRA, valenza binaria | 69 + 57 | ✅ |
| H | Sessione 03: voti, DE + z-score e TSception | 606 | ✅ |
| I | Sessione 03: CBraMod sui voti (con l'emozione votata); REVE sui voti (esplorativo) | 147/147 | ✅ |
| X | REVE sul leave-clip-out con 123 soggetti (1 seed) | 30 | ✅ |
| Y | valenza binaria con 123 soggetti: DE, TSception + EA | 60 | ✅ |
| Z | DE + z-score sulla valenza con clip condivise | 1 | ✅ |
| W | CBraMod ricetta ufficiale sul leave-clip-out con 123 soggetti (seed 3407) | 30 | ✅ |
| J | figure della tesi (solo CPU) | — | ✅ |
| K | riconoscimento della clip (28 classi), protocollo entro soggetto, finestre da 2 e 4 s | 40 | ✅ |

I 13 job REVE rimasti fuori il 2026-12-01 (emozione votata, un fold e i permutati dell'arousal) sono stati completati
nell'ultima sessione di I (`analysis/finale_2026-11-30/selfreport/report_selfreport_nbI_finale.md`).

Rimandato: heatmap con finestre scorrevoli (opzione b, `CHECKLIST_PIANO_B.md` riga 17). F_bis non si lancia (regola
A.4, §7.4).

---

## 3. Dati, protocolli, modelli

### 3.1 Dati
- FACED processed ufficiale (`.pkl`, 32 canali, 250 Hz, filtrato da 0.05 Hz, ICA oculare, riferimento medio). Ultimi
  30 s di ogni clip, ricampionati a 200 Hz con FFT (`scipy.signal.resample`, come lo script ufficiale di CBraMod),
  3 finestre da 10 s non sovrapposte per clip (salvo dove indicato). Scala ×0.01 nel loader (CBraMod usa dati/100);
  feature spettrali in µV. Tutti i 32 canali (mastoidi A1/A2 incluse).
- Artefatti noti nel processed (nessun soggetto escluso, per confrontabilità con la letteratura): campioni oltre
  ±65 000 µV saturati (limite float16) in sub003/004/023/030, tutti di training; vedi §11.
- Ordine di presentazione (paper FACED): blocchi di 4 clip della stessa valenza, ordine delle clip nei blocchi e dei
  7 blocchi randomizzato tra soggetti; 5 s di croce di fissazione prima di ogni clip, ≥ 30 s di riposo dopo i voti.

### 3.2 Protocolli di valutazione
| Nome | Training / validation / test | Clip in test |
|---|---|---|
| `split_fm` (split FM, standard di CBraMod) | soggetti 0–79 / 80–99 / 100–122 | tutte le 28 (condivise con il training) |
| `split_fm_lco` (leave-clip-out) | come split FM; 3 fold di clip: 1/3 delle clip di ogni categoria escluse dal training | «viste» (2/3 rimaste in training) e «nuove» (T_k) |
| `split_fm_sizematched` | come il leave-clip-out, ma ogni soggetto di training vede un sottoinsieme casuale di clip con la stessa numerosità e composizione per classe; le T_k sono viste da circa 2/3 dei soggetti | T_k (scompone il calo in quantità di dati e novità dello stimolo) |
| `split_fm_within` | i soggetti di test entrano nel training con 2 dei 3 segmenti da 10 s di ogni clip e sono testati sul terzo | stesse clip, stesso soggetto |
| `lnso10`, `lnso10_lco`, `lnso10_sizematched` | 10 fold sequenziali sui 123 soggetti (9 × 12 + 15) | come sopra, su 123 soggetti |

Task: `emo9` (9 categorie), `val2` (valenza binaria della categoria), `clip28` (quale delle 28 clip), `sr_*` (voti
del soggetto, §8). Controlli: modelli con la mappa clip → classe permutata (conteggi per classe preservati), per la
memorizzazione; rimozione di bande (`bpA-B`) e di canali (bordo, frontali, temporali, casuali).

### 3.3 Modelli (nome nelle figure → configurazione)
| Nome | Configurazione | Note |
|---|---|---|
| Differential entropy (DE) | `de_asym_lr` | DE + asimmetrie in 5 bande (1–4 … 30–45 Hz) su segmenti da 1 s, regressione logistica |
| DE + z-score | `de_asym_lr_zsub` | standardizzazione per soggetto delle feature (trasduttiva sul soggetto di test, senza label) |
| TSception + EA | `tsception_ea` | Optuna: finestre da 6 s, 28 canali in ordine emisferico |
| TSception + EA (10 s) | `tsception_ding_ea` | metodologia originale (Ding 2022) |
| EEGNet + EA | `eegnet_lawhern_ea` | metodologia originale (Lawhern 2018), finestre da 10 s |
| CBraMod | `cbramod_ft_official` | ricetta ufficiale di fine-tuning, testa `all_patch_reps` |
| CBraMod (LoRA) | `cbramod_lora_r2` | LoRA da Optuna (rango 4, testa ufficiale) |
| CBraMod, da zero | `cbramod_scratch_ft_warmup` | init casuale con warm-up delle LR (§7.4) |
| REVE | `reve_base` | REVE-Base, ricetta ufficiale (`dt.py`) con il dropout dello YAML scelto in validation |

Allineamento: EA (Euclidean alignment) stimato sulle sole clip di training per i soggetti di training e sull'intera
sessione per i soggetti di test (trasduttivo, senza label); per CBraMod l'RMS è riportato alla scala dei dati grezzi
con una scala robusta. BN-α: statistiche di BatchNorm del soggetto, n0 scelto in validation.

### 3.4 Statistica
- Wilcoxon appaiato per soggetto; IC bootstrap sui soggetti; con più seed, metrica = media delle metriche per seed.
- **Famiglie con correzione di Holm** (§9): prima famiglia H1–H4 pre-registrata; seconda famiglia S1–S4 e terza
  T1–T4 aggiunte dopo, ciascuna con Holm solo sulle proprie 4 ipotesi. Tutto il resto è esplorativo.
- Memorizzazione = BA sulle clip viste del modello con label permutate − caso. Guadagno emotivo sulle viste =
  BA viste (label vere) − BA viste (label permutate). Scomposizione a parità di dati: BA_full − BA_unseen =
  (BA_full − BA_size) [quantità di dati] + (BA_size − BA_unseen) [Δstim^size]; Δstim^size corretto =
  Δstim^size − (BA_size^perm − caso) (§7.3).

---

## 4. Riproduzione e gate

| Gate | Criterio | Esito definitivo |
|---|---|---|
| Gate 1, CBraMod | `cbramod_ft_official` su split FM, 3 seed, BA pooled entro circa 2 punti da 0.5509 | **Passato**: 0.5579 (seed 0.5613 / 0.5546 / 0.5578), κ 0.500, F1 pesata 0.563 (paper 0.5509 / 0.5041 / 0.5618); BA media per soggetto 0.558, trial 0.751 |
| Gate 2, pipeline | tutte le config su split FM e leave-clip-out, con tabelle e indici | **Completato** (aggregatore finale del 2026-11-30) |
| Gate di potenza | effetto minimo rilevabile ≤ 2 punti su `lnso10` | **Passato**: 1.5 punti (sd delle differenze TSception − DE 0.059, 123 soggetti); Nadeau–Bengio sui 10 fold +5.1 punti, p 3e-5 |
| Gate R, REVE (stessa metrica di Gate 1) | R1 (solo linear probing) 0.422 ± 0.028; R2 (5 seed, fine-tuning) tra 0.548 e 0.581 (paper 0.5646) | **Non passato**: R1 0.370 (entro 2σ); R2 **0.418 ± 0.016** (seed 42–46: 0.432 / 0.431 / 0.402 / 0.400 / 0.426); R3 (10 seed) 0.421. Scostamento dichiarato, si prosegue (§7.5) |

---

**Metrica dei gate e confronto con i paper.** Gate 1 e Gate R usano la BA pooled su tutte le finestre di test di
split FM per seed, come il codice ufficiale di CBraMod e di REVE (`report.gate1`, `report.gate_r`; valori per seed in
`analysis/finale_2026-11-30/test_clip_nuove_e_paper.md` e nella riga «Gate R» di `risultati.md`). Su split FM ogni
soggetto ha lo stesso numero di finestre per classe, quindi la BA pooled coincide esattamente con la media per soggetto:
CBraMod 0.5579 pooled = 0.558 per soggetto; REVE 0.4181 (5 seed del Gate) e 0.4205 (10 seed) in entrambe le
metriche. Si confrontano con 0.5509 e 0.5646 dei paper. Nelle tabelle REVE «0.420» è la media su 10 seed.

## 5. Risultati definitivi a 9 classi

### 5.1 Clip condivise (split FM, 23 soggetti)
| Modello | BA | Note |
|---|---|---|
| Classe maggioritaria | 0.111 | |
| log-power + LR | 0.200 | |
| DE | 0.185 | |
| DE + z-score | 0.232 | z-score +4.7 (p 0.004) |
| EEGNet (nostro, Optuna, 4 s) + EA | 0.229 | senza EA 0.131 |
| EEGNet originale (10 s) senza / con EA | 0.257 / **0.455** | con la ricetta di CBraMod 0.222 |
| TSception + EA (6 s) / con BN-α | 0.212 / 0.235 | senza EA 0.128 |
| TSception originale (10 s) senza / con EA | 0.138 / 0.214 | |
| CBraMod, ricetta ufficiale | **0.558** (trial 0.751) | |
| CBraMod LoRA | 0.557 | = ufficiale (−0.1, p 0.82) |
| CBraMod da zero, ricetta ufficiale | 0.111 | collassa (classe costante) |
| CBraMod da zero + warm-up | 0.550 | |
| CBraMod pre-addestrato + warm-up | 0.521 | |
| CBraMod a due fasi (LP poi FT) | 0.504 | |
| REVE | 0.420 | LoRA 0.401; da zero 0.119 (collassa) |

Con 123 soggetti (`lnso10`): DE 0.208, DE + z-score 0.287, TSception + EA 0.259 (BN-α +2.8), CBraMod LoRA 0.670.
Con 111 soggetti di training invece di 80 tutti salgono (sugli stessi 23 soggetti di test: TSception +2.3, CBraMod
+1.9); i fold con i soggetti 0–59 danno BA più alte (CBraMod 0.69–0.82 contro 0.57–0.58 per 84–122): forte
eterogeneità tra soggetti. Fold 7–9 contengono i soggetti di validation di Optuna (080–099) ma hanno le BA più basse:
nessun ottimismo visibile.

### 5.2 Clip nuove (leave-clip-out)
| Modello | Clip viste | Clip nuove | Sopra il caso |
|---|---|---|---|
| **23 soggetti** | | | |
| log-power + LR | 0.213 | 0.131 | +2.0 (p 0.012) |
| DE | 0.196 | 0.120 | +0.9 (p 0.42) |
| DE + z-score | 0.270 | **0.145** | +3.4 (p 0.003) |
| EEGNet (nostro) + EA | 0.260 | 0.121 | +1.0 (p 0.08) |
| EEGNet originale (senza EA / + EA) | 0.242 / 0.513 | 0.118 / 0.115 | +0.7 (p 0.14) / +0.4 (p 0.16) |
| TSception + EA (6 s) | 0.247 | 0.130 | +1.8 (p 0.007) |
| TSception originale + EA (10 s) | 0.234 | 0.143 | +3.2 (p 5e-4) |
| CBraMod, ricetta ufficiale | 0.588 | **0.111** | −0.05 (p 0.94) |
| CBraMod LoRA | 0.558 | 0.112 | n.s. |
| CBraMod LoRA + EA | 0.450 | 0.123 | +1.2 (p 0.07) |
| CBraMod da zero + warm-up | 0.570 | 0.123 | +1.2 (p 0.015) |
| CBraMod a due fasi | 0.530 | 0.115 | +0.4 (S2, p Holm 0.185) |
| REVE | 0.449 | 0.128 | **+1.65** (S3, p Holm 0.046) |
| REVE LoRA | 0.452 | 0.130 | +1.9 (p 0.006) |
| **123 soggetti** | | | |
| DE + z-score | 0.323 | **0.166** | **+5.5** (IC +4.7/+6.3, p 9e-19; 83% dei soggetti sopra il caso) |
| TSception + EA + BN-α | 0.310 | 0.154 | +4.3 (p 6e-20) |
| TSception + EA | 0.281 | 0.145 | +3.4 (IC +2.9/+4.0, p 1e-17; 85%) |
| CBraMod LoRA (1 seed) | 0.696 | 0.124 | +1.3 (IC +0.7/+2.0, p 1e-4; 60%) |
| REVE (1 seed) | 0.560 | 0.132 | +2.1 (IC +1.6/+2.7, p 4e-10) |
| CBraMod, ricetta ufficiale (seed 3407) | 0.732 | 0.116 | +0.5 (IC −0.1/+1.1, p 0.048) |

Confronti sulle clip nuove (123 soggetti): DE + z-score − TSception +2.1 (IC +1.3/+2.9, p 4e-6), − TSception con
BN-α +1.2 (p 0.005), − CBraMod LoRA +4.2 (IC +3.2/+5.1, p 3e-12); TSception − CBraMod LoRA +2.1 (p 6e-6). Su 23
soggetti: CBraMod − TSception −1.9 (p 0.035); REVE − CBraMod +1.7 (p 0.17, n.s.); REVE − CBraMod LoRA +1.5
(IC +0.2/+2.8, p 0.04); DE + z-score − CBraMod +3.4 (p 8e-4), − REVE +1.7 (p 0.09). CBraMod LoRA sui 23 soggetti
contro il caso: +0.1 (IC −0.8/+1.1, p 0.47); con 123 soggetti +1.3. Con 123 soggetti (notebook X): REVE − CBraMod LoRA +0.8
(IC +0.05/+1.6, p 0.09); DE + z-score − REVE +3.4 (p 1e-9); TSception − REVE +1.3 (p 0.001). CBraMod ufficiale (notebook W): − CBraMod LoRA −0.8 (p 0.01), REVE − CBraMod ufficiale
+1.6 (p 9e-5), DE + z-score − CBraMod ufficiale +5.0 (p 2e-14). Ordine sulle clip nuove con piena potenza:
DE + z-score > TSception > REVE ≥ CBraMod LoRA > CBraMod ufficiale (al caso).

**Lettura:** più un modello è accurato con le clip condivise, meno generalizza (r = −0.67 tra modelli, figura F2).
Le feature DE partono da 1 Hz (non vedono l'impronta sotto 1 Hz) e sono le migliori sulle clip nuove. Nelle matrici
di confusione delle clip nuove DE riconosce soprattutto disgusto (38%) e neutro (30%).

### 5.3 Memorizzazione della clip
| Modello (leave-clip-out, 23 soggetti) | Memorizzazione (punti sopra il caso) | Guadagno emotivo sulle viste | Corretto rispetto al caso |
|---|---|---|---|
| CBraMod LoRA | 44.5 | +0.3 | +0.1 (n.s.) |
| CBraMod a due fasi | 39.5 | — | — |
| EEGNet originale + EA | 38.0 | +2.2 | +1.8 (p 0.04) |
| REVE | 34.1 | −0.3 | — |
| TSception + EA | 14.2 | −0.6 | −2.5 |
| TSception originale + EA (10 s) | 12.0 | +0.2 | −2.9 |
| DE + z-score | 13.0 | +2.9 (p 0.004) | −0.5 |
| EEGNet originale senza EA | 8.9 | +4.2 | +3.5 (p 3e-4) |
| 123 soggetti: TSception + EA / DE + z-score | 15.7 / 17.0 | — | −2.1 (p 2e-5) / −1.25 (p 6e-4) |

**Identità della clip (notebook K, 28 classi, soggetti di test di split FM, caso 0.036):** CBraMod **0.598**,
EEGNet + EA 0.515, DE + z-score 0.174, TSception 0.141–0.144. Per CBraMod ed EEGNet coincide con la BA emotiva sulle
clip viste (0.588 e 0.513): i modelli accurati riconoscono la clip e da lì la categoria. Sonde lineari sugli
embedding: TSception 0.105, CBraMod (embedding medio da 200 dimensioni) 0.084 — sottostima, perché la media perde
l'identità che la testa da 64 000 dimensioni usa; REVE 0.203 (BA della categoria dedotta dalla clip 0.274).

**Scomposizione a parità di dati (split FM, 23 soggetti, punti):**
| Modello | Totale | Quantità di dati | Δstim^size | Δstim^size corretto | Indice appaiato corretto |
|---|---|---|---|---|---|
| CBraMod LoRA | +44.3 | +7.1 (p 4e-5) | +37.2 | **+2.2** (IC +0.8/+3.7, p 0.006) | +0.1 |
| REVE | +29.1 | +6.8 | +22.3 | +0.6 (p 0.34) | −1.9 |
| EEGNet originale + EA | +33.7 | +3.4 | +30.3 | +1.1 (n.s.) | +1.9 (p 0.04) |
| TSception + EA | +8.4 | +1.6 (p 0.001) | +6.8 | −1.9 (p 0.016) | −2.5 |
| DE + z-score | +9.0 | +0.1 | +8.8 | −1.5 (n.s.) | −0.5 |
| 123 soggetti: TSception + EA | +11.4 | +2.4 (p 2e-8) | +9.0 | −0.3 (IC −1.5/+0.8, n.s.) | −2.1 |
| 123 soggetti: DE + z-score | +12.2 | +0.6 (n.s.) | +11.6 | −1.7 (IC −2.5/−0.9) | −1.25 |

Lettura: il calo dalle clip condivise alle nuove dipende per l'80–100% dalla novità dello stimolo, non dalla quantità
di dati; corretto per la memorizzazione, il vantaggio residuo delle clip viste è ≈ 0 per tutti, salvo CBraMod
(+2.2, H3), che però non si trasferisce alle clip nuove (BA_unseen al caso): sono feature condivise tra le clip di
training della stessa categoria, non emozione generalizzabile.

**Protocollo, finestra e finestre nel tempo (notebook K, figure F9, F11, F13):**
- Entro soggetto / clip condivise / clip nuove: CBraMod 0.573 / 0.558 / 0.111; EEGNet + EA 0.457 / 0.455 / 0.115;
  TSception (10 s) 0.308 / 0.214 / 0.143; DE + z-score 0.275 / 0.232 / 0.145. Per i modelli accurati vedere lo
  stesso soggetto non aggiunge quasi nulla: basta aver visto la clip.
- Finestre da 2 / 4 / 10 s nel leave-clip-out: sulle viste CBraMod 0.362 (4 s) → 0.588, DE 0.206 → 0.238 → 0.270,
  TSception 0.195 → 0.214 → 0.234; sulle nuove invariate (DE 0.138 → 0.145, TSception 0.130 → 0.143, CBraMod
  0.110 → 0.111). EEGNet + EA con finestre da 4 s 0.264 contro 0.455 a 10 s: il salto delle finestre lunghe è il
  contenuto lento.
- Nessuna differenza sistematica tra le 3 finestre della stessa clip (heatmap F11); le clip nuove meglio
  riconosciute sono quelle di disgusto e neutre.

### 5.4 Origine dell'impronta: bande, canali, EMG
| Banda (split FM) | CBraMod LoRA | EEGNet + EA | TSception + EA | REVE |
|---|---|---|---|---|
| piena | 0.557 | 0.455 | 0.212 | 0.420 |
| solo 0–4 Hz | **0.576** (+1.9, p 0.05) | 0.450 (n.s.) | — | — |
| solo 0–30 Hz | 0.567 (+1.0, n.s.) | — | +1.4 (n.s.) | 0.410 (−0.8) |
| passa-alto 1 / 2 Hz | 0.259 / 0.201 | — | — | — |
| solo 4–47 Hz | 0.177 (−38.0) | 0.273 (−18.3) | −1.7 (n.s.) | 0.203 (−21.6) |
| solo 4–30 Hz | 0.179 (−37.6) | — | 0.211 | 0.204 (−21.5, S4) |

- Con 4–30 Hz il crollo di CBraMod è uniforme su tutte le classi (fear da 0.72 a 0.16, sadness da 0.38 a 0.09),
  non specifico di amusement e disgust (le classi più legate ai muscoli facciali).
- Circa il 78% della caduta di CBraMod sta sotto 1 Hz; sopra 30 Hz (EMG) non serve. REVE senza il contenuto sotto
  4 Hz perde 21.5 punti, come EEGNet + EA (−18.3) e 16 punti meno di CBraMod LoRA (p 2e-7); TSception quasi nulla.
- Togliendo il contenuto lento le clip nuove migliorano un poco per EEGNet (4–47 Hz: 0.136, +2.5 sul caso, p 0.007;
  memorizzazione scende da 38.0 a 22.3) ma non per CBraMod (0.119, n.s.); differenza tra i due n.s. (p 0.14).
- **Interpretazione:** l'impronta della clip è un segnale molto lento (derive, potenziali lenti, residui oculari
  sfuggiti all'ICA) **agganciato al contenuto della clip**: con l'ordine randomizzato tra soggetti una deriva legata
  alla posizione nella sessione non può identificare la stessa clip in soggetti diversi. Non approfondito oltre.
- **Canali (split FM):** CBraMod LoRA senza bordo −4.5 (p 2e-5) = frontale (Fp1, Fp2, F7, F8) −1.0 (n.s.) +
  temporale (FC5, FC6, T7, T8) −1.5 (p 0.005); 4 o 8 canali casuali −0.1 / −0.3. REVE: senza bordo −2.3, senza i 4
  frontali −2.9, senza i 4 temporali +0.9, casuali ≈ 0. TSception: nessuna dipendenza.
- **EMG (H4):** BA(4–30 Hz senza 8 canali casuali) − BA(4–30 Hz senza bordo): CBraMod LoRA +2.0 (p Holm 0.022);
  TSception +0.4 (n.s.) su 23 soggetti, +1.4 (IC +0.5/+2.3, p 0.001) su 123; REVE +1.2 (esplorativo).
  Effetto piccolo e non di EMG in senso stretto (la banda sopra 30 Hz non contribuisce).

### 5.5 Allineamento per soggetto (H2 e varianti)
| Modello | Effetto (clip condivise) |
|---|---|
| TSception: EA | **+8.4** (H2, p Holm 2e-6) |
| EEGNet nostro: EA | +9.8 |
| EEGNet originale: EA | **+19.8** (tutti i soggetti migliorano, p 2e-7) |
| DE: z-score | +4.7 (p 0.004) |
| TSception: BN-α | +2.2 (p 1e-4); +0.9 sulle clip nuove (p 0.004) |
| CBraMod LoRA: z-score | −1.7 (p 0.048) |
| CBraMod LoRA: EA | **−16.0** (tutti peggiorano, p 2e-7) |

Lettura: l'EA ruota e mescola i canali, così le patch non hanno più la statistica spaziale e spettrale del
pretraining; l'eterogeneità tra soggetti che EA compensa nei modelli compatti CBraMod la assorbe già. Nessuna
variante cambia il risultato centrale sulle clip nuove.

### 5.6 Pretraining
- **H1 (clip condivise, ricette scelte in validation):** CBraMod pre-addestrato (ricetta ufficiale) 0.558 contro da
  zero con warm-up 0.550: **+0.8** (IC −0.6/+2.2, p Holm 0.21), n.s. Il +2.8 del paper dipende dalla ricetta del
  da-zero; la sensibilità alla ricetta (±3–4 punti) supera l'effetto del pretraining.
- **Clip viste contro nuove (figura F7):** pretraining +1.9 sulle viste (p 0.02), **−1.2 sulle nuove** (IC
  −2.4/−0.0, p 0.065; **S1**, p Holm 0.13); interazione +3.1 (p 0.003). Il pretraining aiuta solo dove la clip è
  già vista.
- A ricetta identica con warm-up: pre-addestrato −3.8 sulle viste (p 7e-5), −0.2 sulle nuove (n.s.).
- **Due fasi (LP poi FT, Kumar et al. 2022):** pre-addestrato 0.504 / clip nuove 0.115 (**S2** +0.4, p Holm 0.185).
  Da zero con gli stessi iperparametri collassa in 12 job su 12: il confronto pre-addestrato contro da zero con
  questa ricetta **non è interpretabile**. Regola A.4: niente F_bis (al caso sulle clip nuove anche con LP-FT).
- REVE da zero: collassa (0.119; 8 job su 12 a classe costante).

### 5.7 REVE-Base (Parte C, esplorativo per il Gate R non passato)
- Gate R non passato (§4); ricetta scelta in validation tra base (0.452), GradScaler (0.459) e **dropout dello YAML
  (0.475, scelto)**.
- Split FM 0.420; leave-clip-out viste 0.449 / nuove 0.128 (**S3 +1.65**, IC +0.4/+2.9, p Holm 0.046);
  memorizzazione 34.1, guadagno emotivo −0.3; parità di dati: Δstim^size corretto +0.6 (n.s.).
- Contro CBraMod: −13.7 su split FM e −13.9 sulle viste (p 2e-7), +1.7 sulle nuove (p 0.17); memorizzazione −10.4
  rispetto a CBraMod LoRA.
- Bande (**S4**): fuori 4–30 Hz +21.5 (p Holm 5e-7). Canali: §5.4. LoRA (rango 16): 0.401 / viste 0.452 / nuove
  0.130.
- Valenza binaria: §6.

---

## 6. Valenza binaria (label di categoria, caso 0.5)

Costruzione (`pianob/data/adapters.py`, task `val2`): positiva = amusement, inspiration, joy, tenderness (12 clip);
negativa = anger, disgust, fear, sadness (12 clip); **le 4 clip neutre sono escluse**, come in FACED-2. Per soggetto:
36 finestre positive e 36 negative (12 clip × 3 finestre); nel leave-clip-out ogni fold esclude 4 clip per classe
(12 finestre per classe sulle clip nuove).

| Modello (seed) | Clip condivise | LCO viste | LCO nuove | Nuove contro 0.5 (Wilcoxon unilaterale, IC bootstrap) |
|---|---|---|---|---|
| DE (1) | 0.543 | 0.553 | 0.509 | +0.9 [−1.2, +3.0], p 0.30 |
| DE + z-score (1) | 0.580 | — | **0.547** | **+4.7** [+1.9, +7.5], p 0.004 |
| TSception + EA (3) | 0.556 | 0.586 | 0.515 | +1.5 [−1.0, +3.9], p 0.13 |
| REVE (3) | 0.673 | 0.702 | **0.545** | **+4.5** [+3.0, +6.0], p 7e-5 |
| CBraMod (3) | **0.728** | 0.729 | **0.549** | **+4.9** [+2.7, +7.2], p 6e-4 |
| DE + z-score, 123 soggetti (1) | — | 0.619 | **0.557** | **+5.7** [+4.4, +7.1], p 1e-12 |
| DE, 123 soggetti (1) | — | 0.574 | 0.532 | +3.2 [+2.0, +4.3], p 6e-7 |
| TSception + EA, 123 soggetti (1) | — | 0.601 | 0.527 | +2.7 [+1.6, +3.9], p 8e-6 |
| TSception + EA + BN-α, 123 soggetti (1) | — | 0.617 | 0.532 | +3.2 [+2.0, +4.4], p 1e-6 |

Appaiati sulle clip nuove, stessi 23 soggetti: DE + z-score − CBraMod −0.2 [−3.1, +2.8], p 0.62; DE + z-score − REVE
+0.2 [−3.0, +3.5], p 0.85; CBraMod − REVE +0.4, p 0.55. Fonte: `analysis/finale_2026-11-30/test_clip_nuove_e_paper.md`.

- **Sulle clip nuove la valenza è sopra il caso di circa 5 punti per DE + z-score, REVE e CBraMod, senza differenze
  tra loro**; DE senza z-score e TSception sono al caso. Il z-score per soggetto delle feature basta a raggiungere i
  foundation model. Il segnale varia per fold di clip (fold 0 il più forte).
- Con le clip condivise il vantaggio è memorizzazione (TSception: totale +4.1 = dati −1.1 + Δstim^size +5.2, corretto
  +2.2 n.s.; memorizzazione 6.3 punti, DE 5.3).
- Con 123 soggetti anche DE e TSception superano il caso sulle clip nuove (+2.7–3.2 punti, notebook Y): su 23
  soggetti l'effetto era troppo piccolo per emergere. DE + z-score resta il migliore (+5.7). DE + z-score su split FM
  (notebook Z): 0.580 (+8.0 [+5.0, +11.0], p 2e-4).
- Seed: la regressione logistica (lbfgs, `pianob/experiments/jobs.py`) è deterministica, quindi un solo seed per DE
  è completo e non sottostima la variabilità tra seed (che è zero); le reti hanno 3 seed (5 per CBraMod a 9 classi).

---

## 7. Decisioni e deviazioni dichiarate

### 7.1 Dati e modelli
- Ricampionamento con FFT (come CBraMod) invece di `resample_poly`, per non introdurre differenze nella riproduzione.
- Campioni oltre ±65 000 µV saturati a 65 000 prima del cast a float16 (bug iniziale: `inf` nella cache 4–30 Hz,
  job invalidati e ripetuti).
- TSception: 28 canali in ordine emisferico (14 coppie simmetriche, linea mediana esclusa), kernel temporali 0.5 /
  0.25 / 0.125 s; `num_T`, `num_S` = numero di kernel.
- CBraMod: codice vendorizzato senza modifiche (commit `b9e9610`), teste senza einops (equivalenza testata). LoRA via
  `torch.nn.utils.parametrize` anche su `in_proj_weight`; con la testa ufficiale LoRA non è «efficiente».
- REVE: codice ufficiale vendorizzato (commit `06a7059a`, MIT), uscita identica al codice ufficiale con gli stessi
  pesi; per REVE le ultime due righe sono `A2, A1` come nel suo codice; canali rimossi davvero (con le posizioni);
  pesi scaricati a ogni sessione in `/tmp` (**deviazione**: non in `/kaggle/working`, per non redistribuirli);
  revisione annotata (`33841986`); batch 64 in micro-batch da 32 con accumulo (stessi gradienti).

### 7.2 Training e selezione
- Ricetta ufficiale di CBraMod: kappa pooled in validation, 50 epoche. Resto: BA media per soggetto in validation,
  patience 10. CE pesata con label smoothing 0.1 (non pesata per la ricetta ufficiale). AMP fp16 su T4.
- Iperparametri sempre scelti in validation, mai sul test.

### 7.3 Indici e ipotesi
- **Correzione della memorizzazione (2026-11-21):** la formula del prompt Δraw − Δperm è distorta (con label
  permutate una clip nuova prende la label delle clip viste simili con probabilità 2/27 < 1/9, quindi
  BA_unseen^perm ≈ 0.076 e il Δcorr è negativo per costruzione). Correzione adottata: Δraw − (BA_seen^perm − 1/K).
- **H3 riformulata prima di vedere i risultati per CBraMod:** «Δstim^size > 0, corretto per permutazione» sul
  protocollo a parità di dati; l'indice appaiato resta come robustezza.
- H3 e H4 si testano sul modello migliore pre-registrato (CBraMod LoRA).
- Δstim con varianti di banda: i permutati devono essere della stessa banda (errore corretto).

### 7.4 Pretraining
- Da zero con la ricetta esatta collassa (init casuale + LR piena dalla prima iterazione; issue #22 del repo):
  **warm-up delle LR per 3 epoche** (0.534 a 1 seed, 0.550 a 3 seed). Il warm-up peggiora il pre-addestrato
  (−3.7, p 8e-6). **Regola per H1:** per ciascun braccio la ricetta con la migliore metrica di selezione in
  validation (pre-addestrato → ufficiale; da zero → warm-up).
- Ricetta a due fasi: Optuna scelse il trial 27 con un seed fortunato (LP piatta, collassi); riselezione in
  validation su 3 seed tra i 4 migliori → **trial 21** (testa appiattita, dropout 0.11, LR backbone 6.5e-5).

### 7.5 REVE
- Gate R non passato dopo la diagnosi (forma e scala dei dati, posizioni, pesi, query cls, clipping, GradScaler,
  dropout, testa e selezione verificati uguali al codice ufficiale). **Scostamento dichiarato**: REVE si riporta come
  esplorativo con la ricetta scelta in validation. Su decisione dell'utente REVE si usa anche sui voti (coda I).
- I confronti di REVE con la scomposizione e la memorizzazione si fanno contro CBraMod LoRA (unica variante con quei
  controlli); gli altri contro la ricetta ufficiale.

### 7.6 Voti (Sessione 03)
- Allineamento delle righe di `After_remark`: **per `vid`** (decisione dell'utente; l'EEG processato è già in ordine
  canonico di vid). Sui 123 soggetti concordanza voto-categoria 0.635 per vid contro 0.127 canonica.
- Controllo dell'ordine delle colonne abbassato da 6 a 4 item su 8 (non previsto dal prompt).
- Soggetti con concordanza ≤ 1/8 (88, 106, 120) esclusi solo nelle analisi di robustezza.

---

## 8. Sessione 03: voti dei soggetti come label

**Disegno.** Ogni voto (0–7, 12 item: joy, tenderness, inspiration, amusement, anger, disgust, fear, sadness,
arousal, valence, familiarity, liking) si scompone in media della clip μ (ottenibile memorizzando la clip) e scarto
individuale r. Tabella 2 × 2: componente tra / entro clip × clip viste / nuove. Target binari (`sr_val_bin`,
`sr_aro_bin`, `_res` = segno dello scarto dalla media della clip, μ dai soli soggetti di training), emozione votata
(`sr_argmax8`, 8 classi). Controlli: modelli addestrati con i residui permutati entro clip; feature residualizzate
sulla clip (`de_asym_lr_zsub_clipres`).

**Descrittive (123 soggetti, figura F12).** Varianza della clip / del soggetto / interazione: valenza 0.42 / 0.08 /
0.49, arousal 0.23 / 0.19 / 0.58; emozioni discrete 42–52% di clip. ICC(2,k) delle medie per clip ≥ 0.97 (split-half
0.98–0.99): le medie per clip sono affidabilissime, il singolo voto molto meno. Valenza più alta sulle clip positive
per il 92% dei soggetti; 7 item discreti su 8 con il massimo sulla propria categoria. Effetto minimo rilevabile
r = 0.043 con 123 soggetti, 0.10 con 23.

**Terza famiglia (Holm su 4, DE + z-score, `lnso10_lco`, clip nuove, unilaterali):**
| | Ipotesi | Risultato |
|---|---|---|
| T1 | valenza, componente entro clip > 0 | +0.029 (p 0.050, p Holm 0.15) |
| T2 | arousal, componente entro clip > 0 | **+0.055** (p 0.0006, **p Holm 0.002**), ma IC incrociato soggetti × clip [−0.003, +0.112] e modello con residui permutati +0.032: solo circa +0.02 è specifico |
| T3 | valenza, componente tra clip > 0 | +0.16 (p Holm 0.44) |
| T4 | voto di valenza meglio della valenza di categoria | no: −3.9 punti (p Holm 1) |

Conferma più pulita di T2: feature e target residualizzati sulla clip, entro clip sulle nuove +0.046 (p 0.003)
contro −0.002 del modello permutato. Valenza individuale nulla (+0.001).

**BA binarie (viste / nuove):**
| Modello, protocollo | Valenza votata | Arousal votato | Valenza di categoria |
|---|---|---|---|
| DE + z-score, 123 soggetti | 0.561 / 0.518 | 0.551 / 0.528 | 0.619 / **0.557** |
| TSception, 123 soggetti | 0.547 / 0.504 | 0.530 / 0.517 | — |
| CBraMod, 123 soggetti | 0.626 / 0.519 | 0.542 / 0.506 | — |
| CBraMod, 23 soggetti | 0.554 / 0.508 (split FM 0.567) | 0.534 / 0.519 | 0.729 / 0.549 |

Scarto individuale (DE, 123 soggetti): valenza 0.513 / 0.505, arousal 0.517 / 0.516; con feature residualizzate
0.502–0.511. Liking 0.561 / 0.521, familiarità 0.546 / 0.506. Emozione votata (caso 0.125): DE 0.227 / 0.161 (123
soggetti), 0.194 / 0.155 (23); TSception 0.161 / 0.150 (23).

**Foundation model sui voti, 23 soggetti, leave-clip-out (contro il caso, Wilcoxon unilaterale, IC bootstrap;
`selfreport/report_selfreport.md` e calcolo dalla `tabella_principale.csv`):**
| Modello | Valenza votata viste / nuove | Arousal votato viste / nuove | Emozione votata viste / nuove (caso 0.125) |
|---|---|---|---|
| CBraMod (3 seed) | 0.554 / 0.508 (+0.8, p 0.30) | 0.534 / **0.519 (+1.9, p 0.006)** | 0.277 / **0.143 (+1.8, p 0.009)** |
| REVE (3 seed) | 0.545 / 0.516 (+1.6, p 0.06) | 0.534 / 0.504 (+0.4, p 0.09) | 0.234 / 0.134 (+0.9, p 0.17) |

Split FM, valenza votata: CBraMod 0.567, REVE 0.544. Componente entro clip di REVE sulle clip nuove: valenza +0.039 /
+0.022 (p 0.13) contro +0.054 del modello permutato; arousal −0.017 (permutato −0.025): **REVE non legge la componente individuale**.
Componente tra clip sulle nuove: valenza −0.01, arousal +0.13 (n.s.). Come per le 9 classi, sulle clip viste i
foundation model seguono la media della clip (tra clip 0.63–0.71) e il guadagno sulle nuove è piccolo o nullo.

**Componente entro clip per CBraMod (123 soggetti, clip nuove):** valenza +0.051 / +0.043 (p 0.002), arousal +0.040
/ +0.030 (p 0.013); ma il modello con residui permutati (split FM leave-clip-out) dà +0.070 sulla valenza (p 0.04):
**il segnale entro clip di CBraMod non è specifico delle label individuali**. TSception: arousal +0.019 (p 0.13),
valenza −0.004; il suo modello permutato dà valori pari o maggiori dei veri (rumore con 23 soggetti).

**Rianalisi delle predizioni a 9 classi (H2 della Sessione 03, `analysis/reanalysis_h2_2026-11-29.json`):** la
valenza e l'arousal implicati dai modelli a 9 classi seguono le medie per clip sulle clip viste (tra clip 0.67–0.93);
sulle clip nuove la componente individuale è ≈ 0 (CBraMod LoRA +0.011 / −0.016; TSception −0.009 / +0.036); tra clip
sulle nuove CBraMod 0.21 (n.s.), TSception 0.27 (valenza, p 0.08) e 0.39 (arousal, p 0.02). Nessuna differenza di
accuratezza tra trial concordanti e discordanti con la categoria.

**Lettura per la tesi:** le label di categoria generalizzano meglio dei voti; la sola componente individuale
rilevabile è una piccola quota dell'arousal (r ≈ 0.04–0.05, al livello dell'effetto minimo rilevabile), vista solo
con DE + z-score su 123 soggetti e non confermata da TSception né in modo specifico da CBraMod.

**Contaminazione del pretraining:** CBraMod pre-addestrato solo su TUEG; REVE su 92 dataset (circa 60 000 ore) con i
dati di valutazione a valle esclusi secondo il paper, FACED tra i compiti a valle [lista completa da verificare,
Tabella 7 del paper].

---

## 9. Ipotesi: tabella definitiva

| | Ipotesi | Modello | Effetto (punti) | IC 95% | p Holm | Esito |
|---|---|---|---|---|---|---|
| H1 | il pretraining aiuta (clip condivise) | CBraMod | +0.8 | −0.6 / +2.2 | 0.21 | non confermata |
| H2 | l'allineamento aiuta | TSception | +8.4 | +6.5 / +10.5 | 2e-6 | **confermata** |
| H3 | vantaggio delle clip viste oltre la memorizzazione (Δstim^size corretto > 0) | CBraMod LoRA | +2.2 | +0.8 / +3.7 | 0.022 | **confermata in senso stretto**, ma non si trasferisce alle clip nuove; con TSception −1.9 (23) e −0.3 (123) |
| H4 | il bordo conta più di canali casuali (4–30 Hz) | CBraMod LoRA | +2.0 | +0.7 / +3.2 | 0.022 | **confermata**, effetto piccolo; il bordo include canali oculari e l'informazione sta sotto 4 Hz |
| S1 | il pretraining aiuta sulle clip nuove | CBraMod | −1.2 | −2.4 / −0.0 | 0.13 | non confermata (segno opposto) |
| S2 | due fasi sopra il caso sulle clip nuove | CBraMod | +0.4 | −0.5 / +1.3 | 0.185 | non confermata |
| S3 | REVE sopra il caso sulle clip nuove | REVE | +1.65 | +0.4 / +2.9 | 0.046 | **confermata** (effetto piccolo) |
| S4 | REVE dipende dal contenuto fuori 4–30 Hz | REVE | +21.5 | +18.6 / +24.2 | 5e-7 | **confermata** |
| T1–T4 | §8 | DE + z-score | | | | solo T2 confermata (arousal individuale, fragile) |

---

## 10. Valori di passaggio superati (non citare)

| Dove compariva | Valore superato | Valore definitivo | Perché |
|---|---|---|---|
| H1, sessione 10 e «ipotesi primarie al 2026-11-23» | p Holm 0.42 | p Holm 0.21 | Holm ricalcolato con H3/H4 definitive (su CBraMod) |
| H3, sessioni 3 e 10 | −1.9, p Holm 0.049 («segno opposto») | +2.2, p Holm 0.022 | H3 pre-registrata sul modello migliore (CBraMod LoRA); il −1.9 è TSception |
| H4, sessioni 5 e 10 | +0.4, p 0.27 / p Holm 0.42 | +2.0, p Holm 0.022 | idem: il valore n.s. è TSception |
| Stima preliminare H1 (3 seed contro 1) | +2.3 | +0.8 | dati completi |
| CBraMod LoRA clip nuove, 60 soggetti | 0.122 | 0.124 (123 soggetti) | 15 fold mancanti completati |
| DE + z-score − CBraMod clip nuove, 60 soggetti | +5.8 | +4.2 (123) | idem |
| Optuna due fasi | trial 27 (val 0.607) | trial 21 | trial 27 collassa; riselezione su 3 seed |
| S1 / Regola A.4 «provvisoria» | — | invariati | confermati dopo la riselezione |
| DE «0.509» come valenza delle clip nuove dei modelli su feature | 0.509 (è DE senza z-score) | DE + z-score 0.547 | sessione 32 e §6 precedente confrontavano i foundation model con DE senza z-score |
| Gate R2 (prima della diagnosi) | 0.4225 ± 0.013 | 0.418 ± 0.016 | job ripetuti con la ricetta scelta (dropout YAML) |
| REVE leave-clip-out | 0.135 (2 fold), 0.455 / 0.132, 0.454 / 0.130 | 0.449 / 0.128 | ricetta scelta e tutti i 9 job |
| REVE memorizzazione | 0.33 (vecchia ricetta) | 34.1 punti | permutati ripetuti |
| S3 | +2.1 (p Holm 0.005); +1.9 (p Holm 0.09) | +1.65 (p Holm 0.046) | ricetta scelta, 9 job su 9 |
| REVE LoRA | 0.395 (2 seed) | 0.401 (3 seed) | |
| REVE senza i 4 frontali | −1.5 (parziale) | −2.9 | 3 seed |
| CBraMod valenza binaria clip nuove | 0.576 (fold 0, 1 seed) | 0.549 (3 fold × 3 seed) | il fold 0 è il più favorevole |
| Coda I, REVE | «saltati per costruzione»; poi «13 non eseguiti» | 39 job su 39 | decisione dell'utente (§7.5) |
| TSception emozione votata | 0.153 / 0.176 | 0.161 / 0.150 | job completati |
| CBraMod con EA / z-score, primo giro | loss al caso in 13 job su 15 | EA −16.0, z-score −1.7 | scala d'ingresso sbagliata, ripetuti con la scala robusta |
| 5 job a 4–30 Hz (notebook A) | loss NaN | ripetuti | `inf` in float16 |
| Twophase pre-addestrato contro da zero | +41.9 sulle viste | non interpretabile | il da-zero collassa 12/12 |
| Gate 2 | «da eseguire» | completato | aggregatore finale |

---

## 11. Limiti, problemi aperti, da verificare

- **Artefatti di grande ampiezza nel processed:** sub023 (A2 rotto, fino a ~327 000 µV), sub030 (OZ e PO4, std
  ~5270 µV), sub004 (picco su OZ, clip 17), sub120 (test, fino a ~6900 µV); oltre 2000 µV anche sub003, sub056,
  sub064 (training). Nessun soggetto di validation oltre 2000 µV. Possibile analisi di sensibilità con clipping
  robusto per canale (non fatta).
- Baseline compatte inizialmente sotto-ottimizzate (Optuna su finestre ≤ 6 s): corretto con le metodologie originali
  a 10 s; il divario CBraMod − miglior compatto scende da circa 34 a 10 punti.
- EEGNet originale a 200 epoche non sempre a convergenza (400 epoche: identico).
- Sonda della clip di CBraMod sottostimata (embedding medio).
- Iperparametri da Optuna su split FM (validation 080–099): nei fold 7–9 di `lnso10` quei soggetti sono di test
  (nessun ottimismo visibile). Tuning annidato non fatto.
- CBraMod sul leave-clip-out a 123 soggetti con 1 seed (budget).
- Gate R non passato: i risultati di REVE sono esplorativi.
- **[DA VERIFICARE]:** ordine A1/A2 nei `.pkl` (non documentato; i primi 30 canali seguono TorchEEG); partizione a
  10 fold di Xu & Plataniotis (implementata sequenziale come CLISA); forma esatta della loro correzione per
  permutazione; lista completa dei dataset di pretraining di REVE.

---

## 12. Figure della tesi

Convenzioni (2026-12-10): nessun titolo dentro le figure (il modello e il protocollo vanno nella didascalia), termini allineati al testo: "seen/unseen clips", "permuted labels", "CBraMod (LoRA)". F1: valori delle clip non viste a sinistra della linea del caso. F5 include REVE e CBraMod ufficiale (123 soggetti). Mappa di calore e matrice di confusione di CBraMod ufficiale ora su 123 soggetti (lnso10_lco).
Aggiornamento: F1 con pannelli più vicini e legenda centrata; F3 "Emotion beyond clip memorization"; F10 assi "Balanced accuracy on clip recognition" / "on emotion recognition of seen clips"; nuova F5_seen (clip viste per soggetto). Notebook V completato (2026-12-10, F4 a split FM, 3 seed): EEGNet + EA solo 0-30 Hz 0.465 (banda piena 0.455), TSception + EA solo 0-4 Hz 0.211 (banda piena 0.212): entrambi conservano tutta l accuratezza sotto i 30 Hz o sotto i 4 Hz. Notebook U completato (2026-12-11, split FM, 3 seed): passa-alto EEGNet + EA 0.455 / 0.371 / 0.309 / 0.273 (nessuno, 1, 2, 4 Hz), TSception + EA 0.212 / 0.216 / 0.207 / 0.195; REVE con allineamento euclideo -10.2 punti (p 2e-7), con z-score per soggetto -1.0 (p 0.33, non significativo); REVE riconoscimento della clip fra 28: 0.414 (caso 0.036), emozione sulle clip viste 0.449. Aggregatore rilanciato il 2026-12-14 con tutti gli zip (V e U compresi): `analysis/finale_2026-11-30/tabella_principale.csv` ha 60 righe nuove (bande e passa-alto di EEGNet e TSception, REVE con allineamento euclideo e z-score, REVE clip28); le 940 righe esistenti sono identiche. Notebook T completato (2026-12-17): predizioni per finestra di DE + z-score (lnso10_lco, risultati identici: nuove 0.166, viste 0.323); nuova heatmap `fig11_heatmap_clip_window_de_asym_lr_zsub` (F11a; le altre heatmap scalano di una lettera, CBraMod ufficiale ora F11d). Media per clip e finestra: viste 32.9%, nuove 16.8%; finestre nuove 17.6 / 17.4 / 15.3%; clip nuove migliori Disgust 1, Disgust 2, Neutral 2; disgust 29-48% su tutte e nove le celle.

File in `figures/` (PDF vettoriale + PNG a 300 dpi), indice completo con percorsi, sezione della tesi, stato e fonte
dei numeri in `figures/INDEX.md`. I testi dentro le figure sono in inglese e senza sigle (nomi dei modelli per
esteso, ipotesi descritte a parole). Tutte le figure sono **definitive** (generate il 2026-11-30 da tutti gli zip).
Nota sui protocolli: F1 usa le clip viste del leave-clip-out (REVE 0.449), F2 la BA di split FM (REVE 0.420).

| Figura | File | Cosa rappresenta | Prestazioni riportate |
|---|---|---|---|
| F1 | `fig01_seen_vs_new_clips` | Per modello, BA sulle clip viste in training (pieno) e sulle clip nuove (vuoto) nel leave-clip-out; a sinistra 23 soggetti di test, a destra 123 soggetti (10 fold) | 23 soggetti: CBraMod 0.588 → 0.111, EEGNet + EA 0.513 → 0.115, REVE 0.449 → 0.128, TSception + EA 0.247 → 0.130, DE + z-score 0.270 → 0.145. 123 soggetti: CBraMod LoRA 0.696 → 0.124, TSception 0.281 → 0.145, DE + z-score 0.323 → **0.166** |
| F2 | `fig02_shared_vs_new_clip_accuracy` | Un punto per modello (numerato, nomi in legenda): BA con clip condivise (split FM) contro BA sulle clip nuove; colori per famiglia | **r = −0.67**: i più accurati con clip condivise (CBraMod 0.558, EEGNet + EA 0.455, REVE 0.420) sono vicini al caso sulle nuove; DE + z-score (0.232) è il più alto sulle nuove (0.145) |
| F3 | `fig03_accuracy_decomposition` | Per modello, in punti sopra il caso: memorizzazione della clip, guadagno emotivo sulle clip viste, generalizzazione alle clip nuove | Memorizzazione: CBraMod LoRA 44.5, EEGNet + EA 38.0, REVE 34.1, TSception 14.2, DE + z-score 13.0. Guadagno emotivo (test 2026-12-14, Wilcoxon unilaterale > 0, Holm sui 6 modelli): DE + z-score +2.9 [+1.5, +4.3] p Holm 0.010, EEGNet + EA +2.2 [+0.6, +3.8] p Holm 0.045; non significativi TSception 10 s +0.2, CBraMod LoRA +0.3, REVE −0.3, TSception −0.6 (p Holm 1). Con 123 soggetti: DE + z-score +4.2 (p 1e-18), TSception +1.3 (p 0.001). Il p 0.004 citato in passato per DE + z-score era il confronto z-score contro DE, non questo test. Clip nuove: DE + z-score 3.4, TSception (10 s) 3.2, REVE 1.6, EEGNet + EA 0.4, CBraMod 0.1 |
| F4 | `fig04_slow_activity_highpass` | A sinistra BA con clip condivise al crescere del passa-alto (0, 1, 2, 4 Hz); a destra banda piena, solo 0–4, 4–47, 0–30 Hz | CBraMod LoRA 0.557 → 0.259 (1 Hz) → 0.201 (2 Hz) → 0.177 (4 Hz); solo 0–4 Hz 0.576, solo 0–30 Hz 0.567. EEGNet + EA 0.455, solo 0–4 Hz 0.450, solo 4–47 Hz 0.273. TSception quasi insensibile |
| F5 | `fig05_new_clips_per_subject` | BA sulle clip nuove per ciascuno dei 123 soggetti, box plot e quota di soggetti sopra il caso | DE + z-score 0.166, 83% sopra il caso; TSception 0.145, 85%; CBraMod LoRA 0.124, 60% |
| F6 | `fig06_hypotheses_forest_plot` | Effetto delle ipotesi H1–H4 e S1–S4 con IC; pieno = significativo dopo Holm | H1 +0.8 (n.s.), **H2 +8.4**, **H3 +2.2**, **H4 +2.0**; S1 −1.2 (n.s.), S2 +0.4 (n.s.), **S3 +1.65**, **S4 +21.5** |
| F7 | `fig07_pretraining_seen_vs_new` | CBraMod pre-addestrato contro da zero (ricette scelte in validation) sulle clip viste e sulle nuove | +1.9 sulle viste (p 0.02), −1.2 sulle nuove (p 0.065) |
| F8 | `fig08_alignment_effect` | Differenza appaiata allineato meno non allineato con clip condivise, per famiglia | EEGNet EA **+19.8**, TSception EA +8.4, DE z-score +4.7; CBraMod z-score −1.7, CBraMod EA **−16.0** |
| F9 | `fig09_protocol_ladder` | Stesso modello con tre protocolli: stesso soggetto e stessa clip, altri soggetti con clip condivise, altri soggetti con clip nuove | CBraMod 0.573 / 0.558 / 0.111, EEGNet + EA 0.457 / 0.455 / 0.115, TSception (10 s) 0.308 / 0.214 / 0.143, DE + z-score 0.275 / 0.232 / 0.145 |
| F10 | `fig10_clip_identity_vs_emotion` | Asse x: BA nel riconoscere quale delle 28 clip; asse y: BA emotiva sulle clip viste | CBraMod 0.598 / 0.588, EEGNet + EA 0.515 / 0.513, DE + z-score 0.174 / 0.270, TSception 0.141–0.144 / 0.234–0.247 |
| F11a–F11f | `fig11_heatmap_clip_window_<config>` (a CBraMod LoRA, b TSception + EA, c CBraMod, d EEGNet + EA, e TSception 10 s, f REVE) | % di finestre corrette per clip (28 righe) e finestra; viste a sinistra, nuove a destra; bianco = caso | Viste / nuove: CBraMod LoRA 69.2 / 12.7%, CBraMod 58.8 / 11.5%, EEGNet + EA 51.1 / 11.7%, REVE 44.4 / 13.1%, TSception + EA 28.2 / 14.7%, TSception 10 s 23.6 / 14.4% |
| CMa–CMf | `fig_confusion_<config>` (a DE + z-score, b TSception + EA, c CBraMod LoRA, d EEGNet + EA, e CBraMod, f REVE) | Matrici di confusione per finestra normalizzate per riga, clip viste e nuove | Recall media viste / nuove: CBraMod LoRA 69.7 / 12.3%, CBraMod 59.0 / 11.0%, EEGNet + EA 51.5 / 11.4%, REVE 45.1 / 12.6%, DE + z-score 32.5 / 16.3%, TSception 28.1 / 14.4%. Sulle nuove DE riconosce soprattutto disgusto (38%) e neutro (30%) |
| F12 | `fig12_rating_variance_components` | Per ogni item dei voti, quota di varianza della clip, del soggetto e dell'interazione soggetto × clip | Clip: emozioni discrete 42–52%, valenza 42%, liking 41%, arousal 23%, familiarità 23%. Interazione: valenza 49%, arousal 58% |
| F13 | `fig13_window_length` | BA nel leave-clip-out con finestre da 2, 4 e 10 s, clip viste e nuove | Viste: CBraMod 0.362 (4 s) → 0.588 (10 s), DE 0.206 → 0.238 → 0.270, TSception 0.195 → 0.214 → 0.234. Nuove invariate |

---

## 13. Appendice: dettagli di implementazione (per il capitolo sui metodi)

### 13.1 CBraMod a due fasi (Parte A della Sessione 02)

- Teste: `flat_official` (= la testa ufficiale), `pool_channel` (media sui patch per canale → 6400 → 256 → K),
  `pool_global` (media su patch e canali → 200 → 256 → K).
- Standardizzazione per soggetto degli embedding (solo teste a pooling): `session` (tutte le finestre del
  soggetto, senza etichette, trasduttiva come EA), `heldout` (per i soggetti di test solo le clip fuori dal fold di
  test, con asserzione). Statistiche: una volta in LP, all'inizio di ogni epoca FT (train) e prima di ogni
  validation, poi sulla rete finale prima del test.
- Ricetta `twophase`: AdamW wd 0.05, one-cycle per fase, label smoothing e warm-up da Optuna, batch 64, clipping
  1.0 in FT, AMP + GradScaler; selezione sulla BA media per soggetto in validation tra le epoche FT, patience 10.
- Optuna `cbramod_twophase`: 30 trial, spazio del prompt, Hyperband fino a 60 epoche globali (LP + FT).
  `subj_embed_norm` è un parametro condizionale (solo teste a pooling).
- Controllo di sanità nella coda: il primo job su split FM deve avere **BA di validation ≥ 0.20**; altrimenti
  fallisce e i job della Parte A non partono. Si usa la validation, non il test, per non prendere decisioni sul test.
- Ablazione A.4 (coda `F_bis`, 36 job): preparata ma **non lanciata** (la regola dice di no). L'aggregatore stampa la decisione secondo la regola del
  prompt (Wilcoxon unilaterale per soggetto contro 1/9, p < 0.05). Se Optuna sceglie già `flat_official`, la coda
  usa la migliore configurazione con testa a pooling (`best_by_head` nel file dell'Optuna) e salta le due varianti
  della standardizzazione. La coda si rigenera dopo aver copiato `hpo_best/cbramod_twophase.json` in `pianob/hpo/best/`.
- Predizione per trial anche dalla media delle **log-probabilità**: nuova colonna `ba_trial_lp`; `ba_trial`
  (media delle probabilità) resta invariata per non cambiare i risultati esistenti.

### 13.2 REVE-Base (Parte C)

- Codice vendorizzato dal repo ufficiale (commit `06a7059a`, MIT): encoder, backbone, `ReveClassifier` con
  pooling "no", StableAdamW. Verificato su CPU: uscita **identica** al codice ufficiale con gli stessi pesi
  (differenza 0 in eval, 1e-6 con il rumore sulle posizioni); StableAdamW identico dopo 25 passi.
- Controlli §R10 superati con pesi casuali: 352 token, ingresso della testa 180.736, **1.807.881** parametri
  allenabili in LP, encoder 69.2 M, conteggi 6720/1680/1932. Ripetuti con i pesi veri nel notebook G.
- Ricetta `reve_official`: porting di `dt.py` (LP 20 epoche lr 5e-3, FT 200 epoche lr 1e-4 dagli ultimi pesi di
  LP, warm-up esponenziale 3/5 epoche, ReduceLROnPlateau sull'accuracy, selezione ed early stopping sulla BA pooled
  di validation con patience > 10, mixup, clipping 2.0, fp16). Varianti di §R8: dropout 0.0, GradScaler spento,
  niente LoRA (A, fedeli al codice); le varianti B (`reve_base_gradscaler`, `reve_base_yamldropout`) sono state provate dopo il Gate R2 non
  passato e scelte in validation: vince il dropout dello YAML (dropout 0.05 in LP, 0.1 in FT).
- Scala: il loader dà dati/100; il modello moltiplica per 0.1, quindi REVE vede dati/1000 come nel codice.
- **Ordine dei canali:** il codice di REVE (e quello di CBraMod) chiama le ultime due righe `A2, A1`. Per REVE si
  usa quest'ordine (posizioni 3D). `faced_meta.CHANNELS` resta `A1, A2` per non cambiare TSception.
- Rimozione dei canali: per REVE i canali si tolgono davvero, insieme alle posizioni. Anche CBraMod li toglie davvero
  (la testa è dimensionata sul numero di canali), quindi la variante "stesso meccanismo di CBraMod" coincide.
- Pesi: scaricati a ogni sessione con il Secret `HF_TOKEN` in `/tmp` (**deviazione**: il prompt diceva
  `/kaggle/working`; lì finirebbero nell'output che ricarichi come Dataset, cioè una copia redistribuibile).
  Revisione risolta al download e annotata nei risultati (`33841986`, sha256 `8ecc6506…`). Caricamento strict; pesi mancanti = errore (§R8.9).
- Riferimenti per i confronti: la scomposizione a parità di dati e la memorizzazione con permutati esistono solo
  per CBraMod **LoRA**, quindi lì REVE si confronta con LoRA; altrove con la ricetta ufficiale.
- Differenza nota dai dati del paper: i campioni oltre ±65 000 µV (saturazione del float16 in sub003/004/023/030,
  soggetti di training) sono tagliati a 65 000.

### 13.3 Voti (Sessione 03)

**Codice:**
- `pianob/selfreport/`: `table` (passo 0: lettura di After_remarks .mat/.pkl, allineamento delle righe deciso
  dalla concordanza argmax8/categoria, controlli bloccanti, colonne z / bin / bin_strict / argmax8 / concordant,
  hash del contenuto), `targets` (task `sr_*`, scarto entro clip con mu dai soli soggetti di training escluso il
  soggetto stesso, permutazione al training dei residui entro clip), `metrics` (residui a due vie, entro clip,
  tra clip, entro soggetto; bootstrap incrociato e sui soggetti; permutazione dei residui entro clip con il
  controllo della ricentratura; ANOVA a effetti casuali incrociati, ICC, split-half, effetto minimo rilevabile),
  `analysis` (unione dei fold, tabelle 2 x 2, rianalisi H2 delle predizioni a 9 classi, terza famiglia).
- Pipeline: label per (soggetto, clip) nei job su feature e neurali, trial senza label esclusi, predizioni per
  trial salvate in `artifacts/srpreds/` (con i modelli permutati interni per DE). Config nuova
  `de_asym_lr_zsub_clipres` (feature residualizzate sulla clip, §5).
**Verificato su `DataStructureOfBehaviouralData.xlsx` (2026-11-27):** campi `score` (voti 0-7 dei 12 item per le 28
clip), `trial` (ordine di presentazione), `vid` (indice della clip 1-28), `Accuracy` e `ResponseTime` (compito
aritmetico tra i blocchi); ordine degli item `joy, tenderness, inspiration, amusement, anger, disgust, fear, sadness,
arousal, valence, familiarity, liking`, identico a quello del codice; valence 0 = molto negativo, 7 = molto positivo.
Il file non dice se le righe di `score` seguono `trial` o `vid`: l'allineamento resta deciso dai dati.

Scelte registrate:
- struttura di After_remark (variabile singolare nei `.mat` veri): `score` 28 x 12 con `trial` e `vid`; righe
  allineate per `vid` (decisione dell'utente, §7.6); ordine delle colonne accettato con almeno 4 item discreti su 8
  col massimo sulla propria categoria e valenza positive > negative; hash del contenuto registrato
  (`EXPECTED_SELFREPORT_SHA`);
- `Stimuli_info.xlsx`: se c'è, deve coincidere con la mappa clip -> classe; se manca, vale la concordanza;
- hash: SHA-256 del contenuto canonico (CSV a formato fisso), non dei byte del parquet (dipendono da pyarrow);
- TSception: `tsception_ding_ea` (metodologia originale, finestre da 10 s), migliore in validation su split FM
  (0.238 su 3 seed contro 0.234 su 5 seed di `tsception_ea`; differenza minima);
- CBraMod: ricetta ufficiale; niente EA;
- IC e p si calcolano sulla predizione mediata sui seed; la metrica riportata è la media delle metriche per seed;
- nulli della correlazione tra clip: permutazione delle clip della predizione;
- label `*_res` di test sulle clip non viste: mu dai voti dei soggetti di training su quelle clip (solo
  valutazione, mai training).

### 13.4 Allineamento, BN-α, controllo EMG, protocollo a parità di dati

**Allineamento**
- **EA:**
  - i soggetti di training lo stimano sulle sole clip di training;
  - i soggetti di test sull'intera sessione (trasduttivo, da dichiarare);
  - per CBraMod, dopo EA o z-score, l'RMS viene riportato a quello dei dati grezzi (`align_rescale`), perché il modello pre-addestrato si aspetta la scala /100.
- **BN-α:**
  - le statistiche del soggetto si stimano con BN in train mode, media cumulativa per batch;
  - in streaming ogni finestra è stimata da sola e poi mediata;
  - n0 scelto in validation tra {8, 32, 128} (riga `n0sel`); n0 = 0 = AdaBN;
  - online: statistiche dalle prime n finestre e valutazione su tutte, più la variante causale `stream`.


**Controlli e indici**
- **Controllo EMG:**
  - si rimuovono 4 coppie simmetriche non di bordo estratte a caso (8 canali) da {F3/F4, FC1/FC2, C3/C4, CP1/CP2, CP5/CP6, P3/P4, PO3/PO4, O1/O2};
  - A1/A2 e P7/P8 sono esclusi dal pool perché laterali;
  - stessa struttura del set di bordo, compatibile con TSception.
  - L'ipotesi primaria H4 confronta direttamente BA(4–30 Hz, senza 8 casuali) con BA(4–30 Hz, senza bordo).
- **Δstim:** Δperm viene da riaddestramenti con la mappa clip → classe permutata (conteggi per classe preservati); la correzione adottata è quella «rispetto al caso» (§7.3), non Δraw − Δperm del prompt.
- **Holm:** separato per ciascuna famiglia di 4 ipotesi (`tools/aggregate.py`); il resto è esplorativo.
- **Controllo della quantità di dati per il leave-clip-out (decisione 2026-11-21).**
  - *Motivo.* Il leave-clip-out addestra su meno trial (18–19 clip su 28 per soggetto; su MUSIN-G sarebbero 9 brani su 12). Una parte del calo rispetto alle clip condivise può quindi dipendere dalla riduzione dei dati e non dalla novità dello stimolo.
  - *Protocollo `split_fm_sizematched`* (`lnso10_sizematched` solo per le 2 config finali). Per ogni fold di clip k:
    - stessi soggetti di training, validation e test del leave-clip-out;
    - ogni soggetto di training usa un sottoinsieme casuale di clip, diverso per soggetto, con la stessa numerosità e composizione per classe del fold k: 2 clip per emozione + le neutre previste;
    - le clip T_k sono viste da circa 2/3 dei soggetti di training;
    - la validation è identica al leave-clip-out (clip di training del fold, senza T_k);
    - il test è sugli stessi esempi della condizione "unseen": stessi soggetti, clip T_k, stesso allineamento (EA stimato sull'intera sessione).
  - *Asserzioni:*
    - finestre di training identiche al fold leave-clip-out;
    - composizione per classe identica per ogni soggetto;
    - ogni clip di T_k vista da almeno un soggetto.
  - *Estrazioni:* seed di sottocampionamento registrato (`draw`); almeno 2 estrazioni per TSception.
  - *Scomposizione per soggetto, con IC bootstrap.* BA_full è il modello split_fm valutato su T_k (condizioni `tk0..2`, ricavate anche dalle predizioni salvate dei job già completati).
    - BA_full − BA_unseen = (BA_full − BA_size) [quantità di dati] + (BA_size − BA_unseen) [Δstim^size];
    - Δstim^size è corretto per permutazione con la stessa correzione "rispetto al caso" dell'indice appaiato: Δstim^size − (BA_size^perm − 1/K);
    - si riporta anche la differenza Δstim^size corretto − indice appaiato corretto, che misura l'effetto della diversità degli stimoli in training. Va riportata anche se le due stime divergono.
  - *Ipotesi H3 di Holm:* diventa "Δstim^size > 0, corretto per permutazione". L'indice appaiato resta come stima di robustezza.
  - *Budget:* circa 10 GPU-h su T4.
    - TSception: 5 seed × 2 estrazioni × 3 fold, più 5 modelli permutati × 3 fold (circa 5 h);
    - CBraMod LoRA: 3 seed × 1 estrazione × 3 fold, più 2 permutati × 3 fold (circa 5 h);
    - DE con z-score: 2 estrazioni con 50 permutazioni interne, su CPU.

    BN-α non si calcola sui job sizematched.
  - *Dataset musicali:* stessa logica predisposta in `DatasetAdapter.stimulus_holdout_plans` (MUSIN-G 9/12, NMED-T 8/10), valutata sugli stessi brani tenuti fuori.

### 13.5 Controlli del Gate 1 (ordine di verifica previsto)

Scala /100; 200 Hz; finestre da 10 s non sovrapposte; ultimi 30 s; mappa delle label; `multi_lr`; testa
`all_patch_reps`; poi AMP disattivato (la run ufficiale è in fp32). Non è servito: il Gate 1 è passato con AMP fp16.

---

## 15. Revisione del relatore (dicembre 2026)

Fonte: `analysis/revisione_2026-12/` (README con la tabella valore attuale → nuovo, CSV, script in `tools/revisione/`);
notebook `nbR1`–`nbR5` (codice `480f8af`). R4 (F8 b-e, F10) completato il 2026-12-24 (codice `408d5cf`).

**Inferenza a 10 fold (F1, G1, G2).** Sostituisce il Wilcoxon sui 123 soggetti: t di Nadeau e Bengio sulle medie per
fold di soggetti (J = 10, gl 9, n1 = 99.7, n2 = 12.3), IC con bootstrap gerarchico (10 000, seed 20261222), Holm per
blocco. Clip nuove contro il caso: DE + z-score 0.166 [0.153, 0.179] p 4e-5; TSception 0.145 p 3e-5; REVE 0.132 p 0.003;
CBraMod LoRA 0.124 p 0.003; **CBraMod 0.116 p 0.22 (non sopra il caso)**; EEGNet + EA 0.118 p 0.08 (non sopra il
caso). DE + z − TSception +2.1 punti, Holm 0.07 (non significativo); − REVE, − LoRA, − CBraMod significativi (Holm ≤
0.01). Differenza minima rilevabile 2.2 punti (prima 1.5). Self-report sulle clip nuove: valenza DE + z p 0.063 (non
significativa), arousal Holm 0.038. Versione a 103 soggetti (senza 81-100): stesse conclusioni, J = 9.
G1 (Tab. 6.7, 123 soggetti): novità corretta DE + z −1.7 [−2.8, −0.5], p 0.035, Holm 0.071 (prima p 1e-4);
TSception −0.3 [−2.3, +1.4], p 0.82. G2: Fig. 6.2 a destra con IC gerarchici e EEGNet.

**Coorti (F2), definizione non verificata (1-61 a 250 Hz, 62-123 a 1000 Hz).** Clip viste: coorte 1-61 più accurata
di 4-13 punti; clip nuove: differenze piccole (DE + z +2.9, REVE +1.6) o nulle.

**Z-score non trasduttivo (F4).** Statistiche solo sulle clip viste: 0.166 → 0.162 (p 0.21), 0.145 → 0.141 (p 0.22):
il risultato principale non dipende dalle clip nuove. Solo clip neutre: −1.2/−2.0 punti sulle nuove. EA sulle clip
viste: nessun cambiamento.

**Disgust ed EMG (F5).** Recall di disgust sulle clip nuove (123 soggetti) 36-39% in tutte le varianti (senza
30-45 Hz, senza bordo, entrambe, controlli casuali); 9 celle su 9 sopra il caso: **non muscolare**.

**Permutazioni (F6).** 10 per TSception ed EEGNet: memorizzazione EEGNet 40.1 punti, **guadagno emotivo EEGNet
+2.2 → +0.1** (non regge); novità corretta EEGNet +1.1 → +0.2, TSception tuned −1.9 → −1.3 (p 0.04).

**Artefatti (F7).** Senza i 7 soggetti: +1.1 punti sulle clip condivise, nulla sulle nuove; clipping ±200 µV:
nessun effetto.

**EEGNet a 10 fold (F8 a).** Viste 0.623, nuove 0.118 (p 0.08), memorizzazione 49.1 punti.

**Holm e permutazioni (H1-H3, 2026-12-23).** Novità corretta a 23 soggetti con Holm su 5 decoder: solo CBraMod LoRA (+2.2, p 0.006, Holm 0.030); il p 0.008 in tesi viene da valori arrotondati, il "Holm 0.022" dalla famiglia H1-H4. Guadagno emotivo (10 permutazioni): solo DE + z (Holm 0.010), EEGNet Holm 1. Famiglie a 10 fold con EEGNet: TSception − EEGNet Holm 0.029 (123) e 0.059 (103); guadagno TSception ed EEGNet Holm 0.056 a 123, 0.046 e 0.027 a 103. Fig. 6.3 con EEGNet (58% sopra il caso).

**R4 (F8 b-e, F10, 2026-12-24).** EEGNet + EA: senza bordo −1.7 punti, 8 casuali +0.5; 4-30 Hz 0.299 (−15.6); a 4-30 Hz
il bordo costa 3.5 punti più dei casuali (p 0.001). Finestra 4 s: viste 0.309, nuove 0.113. Valenza binaria 0.699 /
0.541 (sopra il caso, p 1e-4; pari a DE + z, CBraMod, REVE). Self-report: sopra il caso solo sulle viste. Seed aggiuntivi
(sd tra seed ≤ 0.013): soggetto visto EEGNet 0.453, TSception 0.296, CBraMod 0.563; finestre CBraMod 4 s 0.364 / 0.108,
TSception 4 s 0.204 / 0.131, 2 s 0.185 / 0.128. Figure 9 e 13 con 3 seed.

**REVE (F9).** Stesso soggetto 0.425 (contro 0.420 clip condivise); passa-alto 1/2/4 Hz 0.281/0.238/0.204; solo 0-4 Hz
0.434; finestra 4 s viste 0.289, nuove 0.116. Figure 4 e 9 con REVE.

**Altri dati.** 13 coppie DASM/RASM; 7 soggetti oltre 2000 µV (sub003, 004, 023, 030, 056, 064 di training; sub120 di
test); `sr_val_bintr` 0.542/0.519 (DE + z), 0.528/0.520 (TSception 10 s). Deviazione standard tra seed sullo split
fisso: massimo 0.013 (CBraMod LoRA, REVE).

## 14. Registro delle sessioni (cronologia)

I numeri di questa tabella sono quelli disponibili al momento della sessione. Dove sono stati superati, la nota
**→ definitivo** rimanda al valore finale (vedi anche la sezione 10).

| # | Data | Account / notebook | Job | Esito principale |
|---|---|---|---|---|
| 1 | 21/11 | qualsiasi / smoke test | 8 | Pipeline funzionante sui dati veri; pesi CBraMod caricati, checksum OK. |
| 2 | 21/11 | 1 / A (prima sessione) | 63/156 | Optuna TSception (val 0.239, finestre da 6 s) ed EEGNet (val 0.273). TSception+EA 0.212, EEGNet+EA 0.229, DE 0.185, DE+z-score 0.232. LCO: clip non viste 0.12–0.145. BN-α +2.2 (TSception). |
| 3 | 21–22/11 | 1 / A (ripresa) | 178/208 | Allineamento: +8.4 (TSception), +9.8 (EEGNet); senza EA quasi al caso (0.128–0.131). Scomposizione: dati +1.6, stimolo +6.8, corretto −1.9. Sonda della clip: 10.5% (caso 3.6%). **Bug**: inf in float16 nella cache 4–30 Hz (5 job invalidati, 30 falliti). |
| 4 | 22/11 | 1 / A (codice non aggiornato) | 0 | Run inutile: zip del codice non ricostruito. |
| 5 | 23/11 | 1 / A (ripresa) | 208/208 | EMG: 4–30 Hz senza bordo 0.210 contro piena 0.212; controllo con canali casuali 0.214; H4 n.s. (p 0.27). **→ definitivo:** H4 si testa su CBraMod LoRA: +2.0, p Holm 0.022 (il valore n.s. è TSception). |
| 6 | 23/11 | 2 / B (senza GPU) | 0 | Sessione partita su CPU, 11 h sprecate. Aggiunto lo stop immediato se manca la GPU. |
| 7 | 23/11 | 2 / B | 8/8 | **Gate 1 passato**: 0.5579 pooled (paper 0.5509), BA per soggetto 0.558, trial 0.751. Da zero con ricetta esatta: collasso (0.111). Optuna LoRA: val 0.600. |
| 8 | 24/11 | 1 / A (valenza) | 266/266 | Valenza binaria: clip condivise 0.556 (TSception), 0.543 (DE); **clip non viste 0.515 e 0.509 (n.s.)**; vantaggio da stimolo visto interamente spiegato da memorizzazione. |
| 9 | 24/11 | 2 / B (diagnostica) | 11/11 | Da zero: impara solo con il warm-up delle LR (0.534). |
| 10 | 24/11 | 2 / B (H1) | 16/16 | Da zero + warm-up 0.550 (3 seed); pre-addestrato + warm-up 0.521. **H1 (ricette scelte in validation): +0.008, p 0.21, n.s.** **→ definitivo:** H1 +0.8, p Holm 0.21. |
| 11 | 24/11 | 3 / C (2 sessioni) | 88/88 | **CBraMod su clip non viste al caso**: ufficiale 0.111, LoRA 0.112 (viste 0.588 / 0.558). LoRA = ufficiale su split FM (0.558). Memorizzazione della clip 0.445 sopra il caso. EMG: 4–30 Hz −37.6 punti; senza bordo −4.5. **Varianti EA/z-score di CBraMod non valide** (riscalatura dominata dagli artefatti), invalidate e in ripetizione. |
| 12 | 24/11 | 2 / C (ripetizione, con l'output dell'account 3) | 15/15 | **Allineamento su CBraMod ripetuto con la scala robusta: ora impara in tutti i 15 job, ma non aiuta.** EA 0.397 (−16.0, tutti i 23 soggetti peggiorano); z-score 0.540 (−1.7, p 0.048). Clip non viste con EA 0.123 (+1.2 sul caso, p 0.07, n.s.). |
| 13 | 24/11 | 3 / E | 33/33 | **EEGNet originale (Lawhern 2018, finestre da 10 s) + EA: 0.455**, il doppio del nostro EEGNet+EA (0.229) e sopra lo 0.409 riportato da CBraMod. Senza EA 0.257; con il framework di fine-tuning CBraMod 0.222. Senza EA, clip non viste 0.118 (n.s.). |
| 14 | 24–25/11 | 2 / B (ripresa) | 21/21 | **Il crollo di CBraMod viene tutto da sotto 4 Hz**: passa-alto 4 Hz 0.177 (−38.0), passa-basso 30 Hz 0.567 (+1.0, n.s.). Non è EMG. Bordo frontale −1.0, temporale −1.5, casuali −0.1. |
| 15 | 24–25/11 | 3 / E (ripresa) | 57/57 | **EEGNet originale + EA su clip nuove: 0.115 (al caso)**, viste 0.513, memorizzazione 38.0. Finestre da 4 s 0.264: il salto viene dalla finestra. 400 epoche: nessun cambiamento. TSception originale: 0.214 con EA (= nostro), clip nuove **0.143 (+3.2, p 0.001)**. |
| 16 | 25/11 | 2 / E (ripresa) | 15/15 | **EEGNet+EA con solo 0–4 Hz: 0.450 (= banda piena 0.455)**; con 4–47 Hz 0.273 (−18.3, come le finestre da 4 s). Leave-clip-out a 4–47 Hz: clip nuove **0.136 (+2.5 sul caso, p 0.007; +2.1 sulla banda piena, p 0.03)**. |
| 17 | 25/11 | 4 / B (ripresa) | 18/18 | **CBraMod con solo 0–4 Hz: 0.576 (≥ banda piena 0.555, p 0.05)**. Passa-alto 1 Hz 0.259, 2 Hz 0.201, 4 Hz 0.177: **circa 3/4 della caduta sta sotto 1 Hz**. Leave-clip-out a 4–47 Hz: clip nuove 0.119 (+0.8, n.s.). |
| 18 | 25–26/11 | 3 / D (ripresa) | 211/330 | **Gate di potenza passato**: effetto minimo rilevabile 1.5 punti su 123 soggetti. TSception sui 10 fold 0.259; **clip nuove 0.145 (+3.4 sul caso, p 1e-17)**. Scomposizione su 123 soggetti: dati +2.4, stimolo visto corretto −0.4 (IC95 −1.5/+0.7). CBraMod LoRA sui 10 fold 0.670; clip nuove (60 soggetti, 1 seed) 0.122. **→ definitivo:** CBraMod LoRA su 123 soggetti 0.124 (sessione 21). |
| 19 | 26/11 | 4 / E (ripresa) | 6/6 | Permutati di EEGNet + EA a 4–47 Hz: memorizzazione 22.3 (contro 38.0 a banda piena); divario viste/non viste interamente memorizzazione (corretto −3.7); le clip nuove a 0.136 (+2.5) restano una generalizzazione reale. |
| 20 | 26/11 | rotazione / D (ripresa) | 345/360 | **DE + z-score sulle clip nuove: 0.166 (+5.5 sul caso), meglio di TSception (+2.1, p 4e-6) e di CBraMod (+5.8 su 60 soggetti)**. Permutati di TSception: memorizzazione 15.7, corretto −2.1. DE + z-score: scomposizione corretta −1.7. ΔEMG TSception su 123 soggetti +1.4 (p 0.001). Restano 15 fold di CBraMod (codice vecchio). **→ definitivo:** DE + z-score − CBraMod LoRA sulle nuove +4.2 su 123 soggetti. |
| 21 | 27/11 | S edge 2 / D (ripresa) | 15/15 | **CBraMod LoRA sulle clip nuove con 123 soggetti: viste 0.696, nuove 0.124 (+1.3 sul caso, p 1e-4)**: con piena potenza un residuo minimo sopra il caso, sotto TSception (−2.1) e DE + z-score (−4.2). Solo 2 fold su 30 superano il test di permutazione interno. Notebook D completo. |
| 22 | 26–27/11 | Z edge 3 / F | 50/50 | Optuna a due fasi: vince la testa appiattita (trial 27, 0.607), ma **collassa a classe costante** in 19 job su 33 a due fasi (tutti i 12 da zero). Riselezione su 3 seed in coda. Parte B: pretraining sulle clip nuove −1.2 (p 0.065; S1 p Holm 0.13); da zero con warm-up 0.123 sulle clip nuove. **→ definitivo:** riselezione → trial 21 (sessione 25). |
| 23 | 26–27/11 | S edge 2 / G | 7/41 validi | **Memoria GPU esaurita nel fine-tuning di REVE** con batch 64 su T4 (14.5 GB): 29 job falliti all'inizio della fase FT. Ognuno lasciava un checkpoint da circa 1.1 GB e alla fine il disco di /kaggle/working si è riempito (5 job falliti in scrittura, una riga di `done` troncata, notebook senza output). Correzioni: batch 64 diviso in micro-batch da 32 con accumulo del gradiente (stessi pesi del batch intero, verificato da un test), checkpoint dei job falliti cancellati, allocatore CUDA `expandable_segments`, il controllo preliminare libera la GPU, nessun modello REVE salvato, guardia sullo spazio libero, file jsonl tolleranti a righe troncate; corretto anche il seed letto dal Gate R. Validi: R1 (solo LP, seed 42) 0.370 per finestra (0.439 per trial; obiettivo 0.422 ± 0.028, entro 2σ), 6 job REVE. Prime clip nuove (2 fold, 1 seed): 0.135. **→ definitivo:** REVE clip nuove 0.128 (sessione 36). |
| 24 | 27–28/11 | Z edge 3 / G (ripresa) | circa 22, nessun errore | Micro-batch: nessun esaurimento di memoria, circa 55 min per job REVE. **Gate R2 NON PASSATO: 0.4225 ± 0.013** su 5 seed (42: 0.431, 43: 0.412, 44: 0.413, 45: 0.415, 46: 0.442; intervallo 0.548–0.581). R1 0.370 (entro 2σ). Il fine-tuning aggiunge circa 4 punti di validation al linear probing e si ferma presto. Leave-clip-out (3 seed × 3 fold): viste 0.455, nuove 0.132 (S3 provvisorio), memorizzazione 0.33. Diagnosi (regola della Sessione 02): forma e scala dei dati, posizioni, pesi e query cls coincidono con il codice ufficiale; anche la ricetta (clipping 2.0 da `trainer.clip_grad`, il `clip: 100` dello YAML non è letto; GradScaler spento; dropout 0; testa con init di default; test all'epoca migliore in validation). Restano le varianti di §R8: dropout dello YAML e GradScaler (in fp16 senza GradScaler i gradienti piccoli del fine-tuning possono andare a zero, coerente con un FT che impara poco). Messe in testa alla coda G, scelta solo in validation (margine 0.01). **→ definitivo:** R2 0.418 ± 0.016 con la ricetta scelta; leave-clip-out 0.449 / 0.128; memorizzazione 34.1 (sessioni 29 e 36). |
| 25 | 27–28/11 | S edge 2 / F (ripresa) | 43/43 | Riselezione della ricetta a due fasi su 3 seed: trial 21 0.559, 19 0.547, 16 0.544, 27 0.438 (collasso sul seed 1) → **trial 21** (testa appiattita, dropout 0.11, LR backbone 6.5e-5). Due fasi pre-addestrato: split FM 0.504, leave-clip-out viste 0.530, **nuove 0.115 (S2 +0.4, p Holm 0.185)**, memorizzazione 0.395. **Regola A.4: niente F_bis** (al caso sulle clip nuove anche con LP-FT). Due fasi da zero con gli stessi iperparametri: **collassa a classe costante in 12 job su 12**, quindi il confronto pre-addestrato contro da zero con questa ricetta non è interpretabile (avviso nell'aggregatore). Seconda famiglia: S1 pretraining sulle clip nuove −1.2 (p Holm 0.13), S2 non significativo, S3 REVE sulle nuove +2.1 (p Holm 0.005, provvisorio fino alla scelta della ricetta), S4 in attesa. Ricetta identica con warm-up: il pre-addestrato è **peggiore** del da zero sulle clip viste (−3.8, p 7e-5) e uguale sulle nuove. **→ definitivo:** S3 +1.65, p Holm 0.046; S4 +21.5 (sessione 36). |
| 26 | 28/11 | S edge 2 / H, edge R / I | 0 | Passo 0 fermo: nei `.mat` di FACED la variabile è `After_remark` (singolare), con `Accuracy`/`ResponseTime` vuoti in molti trial. Corretto il lettore. Voti continui 0–7 (cursore). **Allineamento delle righe: decisione dell'utente = `vid`** (righe in ordine di presentazione, `vid[k]` = clip della riga k; l'EEG pre-processato è già in ordine canonico di vid). Sui 3 soggetti d'esempio: concordanza 0.42 e 0.38 contro 0.21 e 0.04 canoniche per sub121 e sub122 (p ≈ 0.002 contro allineamenti casuali); sub120 senza segnale (segnalato, concordanza ≤ 1/8). Si resta fermi solo se l'allineamento canonico spiega i voti meglio di vid. Controllo dell'ordine delle colonne portato da 6 a 4 item su 8 (non previsto dal prompt; caso circa 1 su 8): con 3 soggetti 5 su 8, paura e tristezza più alte sulle clip di disgusto. |
| 27 | 28/11 | — | — | **Figure della tesi** (F1–F8, F11 per 6 modelli, matrici di confusione per 6 modelli) generate da tutti gli zip, descritte nella sezione "Figure della tesi". Nuovi notebook: `nbJ_figures` (figure, solo CPU) e `nbK_confronti` (coda K, 40 job: riconoscimento della clip, protocollo entro soggetto `split_fm_within`, finestre da 2 e 4 s). |
| 28 | 28–29/11 | edge 1 / K | 40/40 | **Riconoscimento della clip**: CBraMod 0.598 e EEGNet + EA 0.515 (caso 0.036) riconoscono quale delle 28 clip su soggetti mai visti con la stessa accuratezza che hanno sulle emozioni con clip viste (0.588 e 0.513); DE 0.174, TSception 0.14. **Entro soggetto**: CBraMod 0.573 contro 0.558 con clip condivise, EEGNet 0.457 contro 0.455, DE 0.275 contro 0.232, TSception 0.308 contro 0.214. **Finestra**: più lunga alza solo le clip viste (CBraMod 0.362 → 0.588), le nuove restano uguali. Figure F9, F10, F13. Notebook H (490/606) e I (52/129): job senza errori, ma l'analisi finale si fermava (`out["all"].clip` = metodo del DataFrame, non la colonna); corretto in `0ffe776` con un test e una prova end-to-end di `run_all` su dati sintetici. |
| 29 | 28–29/11 | Z edge 3 / G (terza sessione) | 23/126 validi | **Diagnosi del Gate R2 chiusa.** Validation media sui seed 42–44: ricetta di base 0.452, GradScaler 0.459, **dropout dello YAML 0.475 (vince, +2.3 > margine 1)**. Test delle varianti (solo diagnostica): dropout 0.421, GradScaler 0.424. I job REVE precedenti sono stati invalidati e ripetuti con il dropout: **R2 = 0.418 ± 0.016** (42: 0.432, 43: 0.431, 44: 0.402, 45: 0.400, 46: 0.426), ancora fuori da 0.548–0.581: **scostamento dichiarato, si prosegue con la Parte C**. Il fine-tuning ora dura di più (circa 56 min per job; 108 per la variante). Leave-clip-out (6 job su 9): viste 0.454, nuove 0.130; **S3 +1.9, p Holm 0.09 (non più significativa)**; REVE contro CBraMod sulle nuove +1.9 (p 0.16). CBraMod, valenza binaria: split FM 0.735 (3 seed); clip nuove 0.576 (solo fold 0, 1 seed, p di permutazione 0.008), da confermare. **→ definitivo:** S3 +1.65, p Holm 0.046; REVE leave-clip-out 0.449 / 0.128; CBraMod valenza sulle clip nuove 0.549 (3 fold × 3 seed). |
| 30 | 29/11 | edge R / I + notebook J | 99/129 (completo per CBraMod) | **Passo 0 sui voti reali superato**: 123 file, allineamento per vid con concordanza 0.635 contro 0.127 canonica, Stimuli_info coincide; soggetti con concordanza ≤ 1/8: 88, 106, 120 (esclusi nelle analisi di robustezza). Hash registrato (`EXPECTED_SELFREPORT_SHA`). I 30 job REVE della coda I sono saltati per costruzione (Gate R non passato): la coda I è finita. **CBraMod sui voti** (BA binaria, caso 0.5): valenza split FM 0.567; leave-clip-out viste 0.554 / nuove 0.508 (23 soggetti) e 0.626 / 0.519 (123 soggetti); arousal 0.542 / 0.506 (123). Tabella 2 x 2 (123 soggetti): componente tra clip 0.83–0.90 sulle viste (memoria della media della clip), 0.10–0.19 sulle nuove; componente entro clip sulle nuove +0.04 (valenza, p 0.002) e +0.03 (arousal, p 0.013), ma il **modello di controllo addestrato con i residui del voto permutati** (1 solo, split FM) dà lo stesso valore (+0.07, p 0.04): il segnale entro clip non è specifico delle label individuali. Da giudicare con la terza famiglia (DE, 50 permutati, notebook H). Notebook J: 20 figure (senza gli output di K, H e I in input mancavano F9, F10, F12, F13; nel repository ci sono tutte e 24). **→ superato:** REVE sui voti aggiunto come esplorativo (sessione 31). |
| 31 | 29/11 | — | — | Coda I estesa a 138 job: **emozione votata dal soggetto** (`sr_argmax8`, 8 classi) anche per CBraMod (leave-clip-out, 3 seed, 9 job); **REVE sui voti diventa esplorativo anche con il Gate R non passato** (decisione dell'utente; scostamento dichiarato, ricetta scelta in validation in G): 30 job, circa 14 ore con 2 GPU. Il notebook I ora richiede Internet ON e il Secret `HF_TOKEN`. |
| 32 | 29/11 | S edge 2 / L (prima sessione) | — | Coda I a 147 job: emozione votata anche per REVE (9 job in fondo). **Valenza binaria sulle clip nuove (3 seed, 23 soggetti): CBraMod 0.549, REVE 0.545**, contro TSception 0.515 e DE 0.509 (non significativi) [**→ definitivo:** DE + z-score fa 0.547, come i foundation model; lo 0.509 è DE senza z-score, §6]: i foundation model superano il caso di circa 5 punti sulla valenza, mentre sulle 9 classi restano al caso; il segnale varia per fold (fold 0 il più forte). Clip viste: CBraMod 0.729, REVE 0.702. Canali REVE: senza bordo −2.3, senza i 4 frontali −1.5 (parziale). LoRA REVE 0.395 (2 seed). **→ definitivo:** REVE senza i 4 frontali −2.9, LoRA 0.401 (sessione 36). |
| 33 | 29/11 | S edge 2 / H | parziale (solo JSON e rapporto della fase 1) | **Voti, descrittive** (123 soggetti): nessun NaN o valore fuori scala; valenza più alta sulle clip positive per il 92% dei soggetti; 7 item discreti su 8 con il massimo sulla propria categoria (la gioia ha il massimo sul divertimento). Varianza: valenza clip 0.42, soggetto 0.08, residuo 0.49; arousal 0.23 / 0.19 / 0.58. ICC(2,k) 0.99 e 0.97, split-half 0.99 e 0.98: le medie per clip sono affidabilissime, il singolo voto molto meno. Effetto minimo rilevabile: r = 0.043 con 123 soggetti, 0.10 con 23. **DE + z-score, 123 soggetti, leave-clip-out**: valenza votata viste 0.561 / nuove 0.518 (memorizzazione della clip 6.1 punti, guadagno oltre la memoria circa 0), contro **0.557 sulle nuove con la valenza di categoria**: la label di categoria generalizza meglio di quella votata. Arousal votata 0.551 / 0.528. Scarto individuale (segno del voto rispetto alla media della clip): valenza 0.513 / 0.505, arousal 0.517 / 0.516; con le feature residualizzate sulla clip 0.502–0.511: **nessuna componente individuale rilevabile con DE**. Test di permutazione per fold (50 permutazioni dei residui entro clip) sulle clip nuove: valenza 0 fold su 30 con p < 0.05, arousal 1, scarto della valenza 2: compatibile con il nullo. Emozione votata (8 classi, caso 0.125): DE viste 0.227 / nuove 0.161 (123 soggetti), 0.194 / 0.155 (23); TSception 0.153 / 0.176. Liking 0.561 / 0.521, familiarità 0.546 / 0.506. TSception sui voti (123): valenza 0.547 / 0.504, arousal 0.530 / 0.517. Corretto il livello di caso dell'indice di memorizzazione per 8 e 28 classi (era 0.5). Mancano tabelle 2 x 2 e terza famiglia (servono lo zip o `report_selfreport.md`). **→ definitivo:** TSception emozione votata 0.161 / 0.150 (sessione 35). |
| 34 | 29/11 | S edge 2 / H (zip) | 583/606 | **Terza famiglia (Holm su 4, DE + z-score, 123 soggetti, clip nuove)**: T1 valenza entro clip +0.029 (p 0.050, Holm 0.15); **T2 arousal entro clip +0.055 (p 0.0006, Holm 0.002)**, ma con l'IC bootstrap incrociato soggetti × clip [−0.003, +0.112] che tocca lo zero e il modello addestrato con i residui permutati a +0.032: della correlazione osservata solo circa +0.02 è specifica; T3 valenza tra clip +0.16 (n.s.); T4 label votata meglio della categoria: no (−3.9 punti). Conferma più pulita: arousal con feature e target residualizzati sulla clip, entro clip sulle nuove +0.046 / +0.039 (p 0.003) contro un modello permutato a −0.002. **Valenza individuale: nulla** (scarto +0.001). Lettura: una piccola componente individuale dell'arousal (r ≈ 0.04–0.05, al livello dell'effetto minimo rilevabile), nessuna per la valenza. **Rianalisi H2** (predizioni a 9 classi di tutte le sessioni, rifatta in locale perché nel notebook era vuota per input mancanti): la valenza e l'arousal implicate dai modelli a 9 classi seguono le medie per clip sulle clip viste (tra clip 0.67–0.93), ma sulle clip nuove la componente individuale è circa 0 (CBraMod LoRA 123 soggetti: +0.011 valenza, −0.016 arousal; TSception −0.009 / +0.036); tra clip sulle nuove CBraMod 0.21 (n.s.), TSception 0.27 (valenza, p 0.08) e 0.39 (arousal, p 0.02). Accuratezza a 9 classi sui trial concordanti contro discordanti: nessuna differenza significativa. Il notebook H ora rifà la rianalisi se l'ha trovata vuota. Mancano 23 job di TSception. |
| 35 | 29/11 | S edge 2 / H (zip finale) | 606/606 | **Notebook H chiuso.** Terza famiglia e tabelle di DE invariate (T2 arousal entro clip +0.055, Holm 0.002; valenza nulla). Completati i 23 job di TSception: scarto individuale sulle clip nuove (123 soggetti) arousal +0.019 / +0.012 (p 0.13), valenza −0.004 / −0.011 (p 0.58); valenza votata viste 0.547 / nuove 0.504, arousal 0.530 / 0.517; emozione votata (23 soggetti, caso 0.125) viste 0.161 / nuove 0.150. Il controllo con label permutate al training di TSception (un solo modello) dà valori entro clip pari o maggiori dei veri (fino a +0.076 sulle clip nuove con 23 soggetti): con 23 soggetti le stime entro clip di TSception sono rumore. **Lettura finale per la tesi:** la piccola componente individuale dell'arousal si vede solo con DE + z-score a 123 soggetti; TSception non la conferma. La rianalisi H2 nel notebook resta vuota perché H non riceve le predizioni a 9 classi delle altre sessioni: fa fede quella locale (`analysis/reanalysis_h2_2026-11-29.json`). Nessuna figura cambia (F12 usa solo i voti). |
| 36 | 30/11 | edge 1 / G (quinta sessione) + S edge 2 / L (seconda) | 69/69 + 57/57 | **Coda REVE chiusa.** Gate R: R2 0.418 ± 0.016 (5 seed), R3 0.421 (10 seed): **non passato**, scostamento dichiarato. Leave-clip-out (3 fold × 3 seed): viste 0.449, nuove 0.128; **S3 +1.65 punti sopra il caso (IC [+0.4, +2.9], p Holm 0.046): REVE è l'unico foundation model sopra il caso sulle clip nuove**, ma l'effetto è piccolo e la differenza con CBraMod sulle nuove non è significativa (+1.7, p 0.17). REVE da zero collassa al caso (8 job su 12 con classe costante). **S4 bande**: senza 0–4 Hz (4–30 o 4–47 Hz) REVE perde 21.5 punti (p Holm 5e-7), con 0–30 Hz solo 0.8: anche REVE vive sotto i 4 Hz, ma il calo è 16 punti minore di quello di CBraMod LoRA. Scomposizione (split FM): totale 29.1 punti, quantità di dati 6.8, effetto stimolo a parità di dati 22.3 che **corretto per permutazione diventa +0.6 (p 0.34)**: tutto il vantaggio sulle clip viste è memoria della clip (memorizzazione 34.1 punti, guadagno emotivo −0.3). Sonda di identità della clip: 0.20 (caso 0.036). Canali (3 seed): senza bordo −2.3, senza i 4 frontali −2.9, senza i 4 temporali +0.9, 4 o 8 canali casuali circa 0; con 4–30 Hz, togliere il bordo costa 1.2 punti più di 8 canali casuali. LoRA (rango 16): split FM 0.401, leave-clip-out viste 0.452 / nuove 0.130. **Valenza binaria (3 seed)**: split FM REVE 0.673, CBraMod 0.728; leave-clip-out nuove REVE 0.545, CBraMod 0.549, viste 0.702 e 0.729. Figure rigenerate con tutti gli zip: nessuna voce più provvisoria (F1, F2, F3, F6, F11f, CMf aggiornate). |
| 37 | 30/11–01/12 | edge R / I (ultime sessioni) | 134/147 | **Coda I chiusa.** Analisi finale corretta (seed con fold mancanti esclusi, `494d52b`). REVE sui voti (23 soggetti, leave-clip-out): valenza viste 0.545 / nuove 0.516 (p 0.06), arousal 0.536 / 0.507; componente entro clip sulle nuove +0.039 (valenza, n.s., permutato +0.054), arousal −0.010. CBraMod emozione votata viste 0.277 / nuove 0.143 (+1.8, p 0.009). 13 job REVE non eseguiti (emozione votata, un fold dell'arousal, permutati dell'arousal): esperimenti chiusi senza rilanciarli. Terza famiglia, ipotesi H e S e figure invariate. |
| 38 | 01/12 | edge R / I (ultima) | 147/147 | Completati i 13 job REVE mancanti. REVE emozione votata viste 0.234 / nuove 0.134 (+0.9, p 0.17, al caso); arousal votato (3 seed) 0.534 / 0.504 (p 0.09); componente entro clip dell'arousal sulle nuove −0.017, permutato −0.025. Nessuna conclusione cambia. |
| 39 | 03–04/12 | Y, Z | 60/60, 1/1 | Valenza binaria con 123 soggetti sulle clip nuove: DE 0.532, TSception + EA 0.527 (con BN-α 0.532), tutti sopra il caso (p ≤ 8e-6), sotto DE + z-score (0.557). DE + z-score su split FM 0.580. |
| 40 | 04/12 | X | 30/30 | REVE sul leave-clip-out con 123 soggetti: viste 0.560, nuove 0.132 (+2.1 sul caso, p 4e-10); contro CBraMod LoRA +0.8 (p 0.09), sotto DE + z-score (−3.4) e TSception (−1.3). Figura F1 con REVE anche nel pannello dei 123 soggetti. Esperimenti chiusi. |
| 41 | 06/12 | W | 30/30 | CBraMod ricetta ufficiale con 123 soggetti: viste 0.732, nuove 0.116 (+0.5, p 0.048, IC che tocca lo zero); sotto LoRA (−0.8, p 0.01), REVE (−1.6) e DE + z-score (−5.0). F1 aggiornata. |

- **Sessione 01 (2026-11-20).** Pipeline completa: packing, split con asserzioni anti-leakage; baseline su feature,
  EEGNet, TSception, CBraMod (ufficiale, da zero, LoRA, EA/z-score); BN-α, Optuna (SQLite riprendibile, 2 shard),
  coda con dipendenze e 2 worker; guardia del tempo, checkpoint e ripresa; Δstim, ΔEMG, sonda della clip,
  statistica, aggregatore; notebook e zip. Test pytest su CPU (leakage, LoRA, EA, metriche, end-to-end, Optuna,
  ripresa): 83 test passano al 2026-11-30.
