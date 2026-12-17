# Figure della tesi

Generate da `tools/make_figures.py`. I testi dentro le figure sono in inglese e senza sigle; le descrizioni qui sotto sono in italiano. Ogni figura esiste in PDF (vettoriale, per la tesi) e PNG a 300 dpi, nella cartella `figures/`.

Generazione: 2026-12-17, codice `c2fa05b`. Input: `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0a581a1e-results_nbK_confronti.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `13da8c9b-results_nbH_selfreport_feature_3.zip`, `1f5c46e0-results_nbF_ricetta_pretraining_1.zip`, `24bea583-results_nbI_selfreport_cbramod.zip`, `28180021-results_account3_nbE_3.zip`, `2a7f1b9e-results_nbH_selfreport_feature.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `745d55d4-results_nbL_reve_2.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b05e9184-output_notebook_G.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fa6dd679-results_nbF_ricetta_pretraining.zip`, `fea5b4fd-results_rotation_nbD_1.zip`, `03cb4b07-results_nbI_selfreport_cbramod_3.zip`, `1c5bda8c-results_nbI_selfreport_cbramod_4.zip`, `5b22c3a4-results_nbY_valenza_lnso10.zip`, `728f12d4-results_nbZ_valenza_de.zip`, `bba077f7-results_nbX_reve_lnso10.zip`, `696becce-results_nbW_cbramod_lnso10.zip`, `93cac155-results_nbV_bande.zip`, `59b20423-results_nbU_figure_1.zip`, `131a794d-results_nbT_heatmap_de.zip`.

Sigle usate solo in questo indice (non nelle figure): BA = balanced accuracy per finestra, media per soggetto; IC = intervallo di confidenza al 95% sui soggetti; split FM = protocollo standard con tutte le 28 clip in training e test (23 soggetti di test); leave-clip-out = 1/3 delle clip escluse dal training (`split_fm_lco` con 23 soggetti di test, `lnso10_lco` con 10 fold sui 123 soggetti); H1-H4 e S1-S4 = ipotesi della prima e della seconda famiglia (vedi F6).

## Nomi dei modelli nelle figure

| Nome nella figura | Configurazione |
|---|---|
| Differential entropy | `de_asym_lr` |
| Differential entropy + z-score | `de_asym_lr_zsub` |
| TSception | `tsception_noalign` |
| TSception + Euclidean alignment | `tsception_ea` |
| TSception + Euclidean alignment (10-s windows) | `tsception_ding_ea` |
| EEGNet | `eegnet_lawhern` |
| EEGNet + Euclidean alignment | `eegnet_lawhern_ea` |
| CBraMod | `cbramod_ft_official` |
| CBraMod (LoRA) | `cbramod_lora_r2` |
| CBraMod, no pretraining | `cbramod_scratch_ft_warmup` |
| REVE | `reve_base` |

## Elenco

| ID | Sezione della tesi | Stato | Titolo | PDF | PNG |
|---|---|---|---|---|---|
| [F1](#f1) | 4.2 Generalizzazione a clip nuove | definitiva | Clip viste contro clip nuove per modello | [`figures/fig01_seen_vs_new_clips.pdf`](fig01_seen_vs_new_clips.pdf) | [`figures/fig01_seen_vs_new_clips.png`](fig01_seen_vs_new_clips.png) |
| [F2](#f2) | 4.2 Generalizzazione a clip nuove | definitiva | Accuratezza con clip condivise contro accuratezza su clip nuove | [`figures/fig02_shared_vs_new_clip_accuracy.pdf`](fig02_shared_vs_new_clip_accuracy.pdf) | [`figures/fig02_shared_vs_new_clip_accuracy.png`](fig02_shared_vs_new_clip_accuracy.png) |
| [F3](#f3) | 4.3 Memorizzazione dello stimolo | definitiva | Di cosa è fatta l'accuratezza sopra il caso | [`figures/fig03_accuracy_decomposition.pdf`](fig03_accuracy_decomposition.pdf) | [`figures/fig03_accuracy_decomposition.png`](fig03_accuracy_decomposition.png) |
| [F4](#f4) | 4.4 Origine dell'impronta della clip (bande e finestre) | definitiva | L'impronta lenta: curva del passa-alto e bande | [`figures/fig04_slow_activity_highpass.pdf`](fig04_slow_activity_highpass.pdf) | [`figures/fig04_slow_activity_highpass.png`](fig04_slow_activity_highpass.png) |
| [F5](#f5) | 4.2 Generalizzazione a clip nuove | definitiva | Clip nuove: distribuzione per soggetto | [`figures/fig05_new_clips_per_subject.pdf`](fig05_new_clips_per_subject.pdf) | [`figures/fig05_new_clips_per_subject.png`](fig05_new_clips_per_subject.png) |
| [F5_seen](#f5_seen) | 4.2 Generalizzazione a clip nuove | definitiva | Clip viste: distribuzione per soggetto | [`figures/fig05_seen_clips_per_subject.pdf`](fig05_seen_clips_per_subject.pdf) | [`figures/fig05_seen_clips_per_subject.png`](fig05_seen_clips_per_subject.png) |
| [F6](#f6) | 4.6 Ipotesi pre-registrate | definitiva | Forest plot delle ipotesi (prima e seconda famiglia) | [`figures/fig06_hypotheses_forest_plot.pdf`](fig06_hypotheses_forest_plot.pdf) | [`figures/fig06_hypotheses_forest_plot.png`](fig06_hypotheses_forest_plot.png) |
| [F7](#f7) | 4.5 Pretraining e allineamento per soggetto | definitiva | Pretraining: interazione clip viste x clip nuove | [`figures/fig07_pretraining_seen_vs_new.pdf`](fig07_pretraining_seen_vs_new.pdf) | [`figures/fig07_pretraining_seen_vs_new.png`](fig07_pretraining_seen_vs_new.png) |
| [F8](#f8) | 4.5 Pretraining e allineamento per soggetto | definitiva | Effetto dell'allineamento per soggetto per famiglia di modelli | [`figures/fig08_alignment_effect.pdf`](fig08_alignment_effect.pdf) | [`figures/fig08_alignment_effect.png`](fig08_alignment_effect.png) |
| [F9](#f9) | 4.1 Protocolli di valutazione e accuratezza riportata | definitiva | Scala dei protocolli di valutazione | [`figures/fig09_protocol_ladder.pdf`](fig09_protocol_ladder.pdf) | [`figures/fig09_protocol_ladder.png`](fig09_protocol_ladder.png) |
| [F10](#f10) | 4.3 Memorizzazione dello stimolo | definitiva | Riconoscimento della clip contro riconoscimento dell'emozione | [`figures/fig10_clip_identity_vs_emotion.pdf`](fig10_clip_identity_vs_emotion.pdf) | [`figures/fig10_clip_identity_vs_emotion.png`](fig10_clip_identity_vs_emotion.png) |
| [F13](#f13) | 4.4 Origine dell'impronta della clip (bande e finestre) | definitiva | Lunghezza della finestra: clip viste e clip nuove | [`figures/fig13_window_length.pdf`](fig13_window_length.pdf) | [`figures/fig13_window_length.png`](fig13_window_length.png) |
| [F12](#f12) | 5.1 Voti dei soggetti: componente della clip e componente individuale | definitiva | Voti: varianza della clip, del soggetto e individuale | [`figures/fig12_rating_variance_components.pdf`](fig12_rating_variance_components.pdf) | [`figures/fig12_rating_variance_components.png`](fig12_rating_variance_components.png) |
| [F11a](#f11a) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, Differential entropy + z-score | [`figures/fig11_heatmap_clip_window_de_asym_lr_zsub.pdf`](fig11_heatmap_clip_window_de_asym_lr_zsub.pdf) | [`figures/fig11_heatmap_clip_window_de_asym_lr_zsub.png`](fig11_heatmap_clip_window_de_asym_lr_zsub.png) |
| [F11b](#f11b) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, CBraMod (LoRA) | [`figures/fig11_heatmap_clip_window_cbramod_lora_r2.pdf`](fig11_heatmap_clip_window_cbramod_lora_r2.pdf) | [`figures/fig11_heatmap_clip_window_cbramod_lora_r2.png`](fig11_heatmap_clip_window_cbramod_lora_r2.png) |
| [F11c](#f11c) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, TSception + Euclidean alignment | [`figures/fig11_heatmap_clip_window_tsception_ea.pdf`](fig11_heatmap_clip_window_tsception_ea.pdf) | [`figures/fig11_heatmap_clip_window_tsception_ea.png`](fig11_heatmap_clip_window_tsception_ea.png) |
| [F11d](#f11d) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, CBraMod | [`figures/fig11_heatmap_clip_window_cbramod_ft_official.pdf`](fig11_heatmap_clip_window_cbramod_ft_official.pdf) | [`figures/fig11_heatmap_clip_window_cbramod_ft_official.png`](fig11_heatmap_clip_window_cbramod_ft_official.png) |
| [F11e](#f11e) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, EEGNet + Euclidean alignment | [`figures/fig11_heatmap_clip_window_eegnet_lawhern_ea.pdf`](fig11_heatmap_clip_window_eegnet_lawhern_ea.pdf) | [`figures/fig11_heatmap_clip_window_eegnet_lawhern_ea.png`](fig11_heatmap_clip_window_eegnet_lawhern_ea.png) |
| [F11f](#f11f) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, TSception + Euclidean alignment (10-s windows) | [`figures/fig11_heatmap_clip_window_tsception_ding_ea.pdf`](fig11_heatmap_clip_window_tsception_ding_ea.pdf) | [`figures/fig11_heatmap_clip_window_tsception_ding_ea.png`](fig11_heatmap_clip_window_tsception_ding_ea.png) |
| [F11g](#f11g) | 4.3 Memorizzazione dello stimolo | definitiva | Heatmap clip x finestra, REVE | [`figures/fig11_heatmap_clip_window_reve_base.pdf`](fig11_heatmap_clip_window_reve_base.pdf) | [`figures/fig11_heatmap_clip_window_reve_base.png`](fig11_heatmap_clip_window_reve_base.png) |
| [CMa](#cma) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, Differential entropy + z-score | [`figures/fig_confusion_de_asym_lr_zsub.pdf`](fig_confusion_de_asym_lr_zsub.pdf) | [`figures/fig_confusion_de_asym_lr_zsub.png`](fig_confusion_de_asym_lr_zsub.png) |
| [CMb](#cmb) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, TSception + Euclidean alignment | [`figures/fig_confusion_tsception_ea.pdf`](fig_confusion_tsception_ea.pdf) | [`figures/fig_confusion_tsception_ea.png`](fig_confusion_tsception_ea.png) |
| [CMc](#cmc) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, CBraMod (LoRA) | [`figures/fig_confusion_cbramod_lora_r2.pdf`](fig_confusion_cbramod_lora_r2.pdf) | [`figures/fig_confusion_cbramod_lora_r2.png`](fig_confusion_cbramod_lora_r2.png) |
| [CMd](#cmd) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, EEGNet + Euclidean alignment | [`figures/fig_confusion_eegnet_lawhern_ea.pdf`](fig_confusion_eegnet_lawhern_ea.pdf) | [`figures/fig_confusion_eegnet_lawhern_ea.png`](fig_confusion_eegnet_lawhern_ea.png) |
| [CMe](#cme) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, CBraMod | [`figures/fig_confusion_cbramod_ft_official.pdf`](fig_confusion_cbramod_ft_official.pdf) | [`figures/fig_confusion_cbramod_ft_official.png`](fig_confusion_cbramod_ft_official.png) |
| [CMf](#cmf) | 4.3 Memorizzazione dello stimolo | definitiva | Matrici di confusione, REVE | [`figures/fig_confusion_reve_base.pdf`](fig_confusion_reve_base.pdf) | [`figures/fig_confusion_reve_base.png`](fig_confusion_reve_base.png) |

<a id="f1"></a>

## F1 — Clip viste contro clip nuove per modello

File: [`figures/fig01_seen_vs_new_clips.pdf`](fig01_seen_vs_new_clips.pdf), [`figures/fig01_seen_vs_new_clips.png`](fig01_seen_vs_new_clips.png)

![F1](fig01_seen_vs_new_clips.png)

- Sezione della tesi: 4.2 Generalizzazione a clip nuove
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `745d55d4-results_nbL_reve_2.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Protocollo: **leave-clip-out** (`split_fm_lco` a sinistra, 23 soggetti di test; `lnso10_lco` a destra, 10 fold sui 123 soggetti). Per ogni modello BA sulle clip viste in training (pieno), cioè le 2/3 di clip del fold rimaste in training, e sulle clip nuove (vuoto). Attenzione: il valore 'viste' NON è la BA di split FM di F2 (es. REVE 0.449 qui contro 0.420 in F2), perché il modello è addestrato su meno clip e valutato solo su quelle. Mostra il rovesciamento: i modelli più accurati sulle clip viste sono i peggiori sulle nuove.

Numeri principali: `{"REVE (split_fm_lco)": {"seen": 0.449, "new": 0.128}, "CBraMod (split_fm_lco)": {"seen": 0.588, "new": 0.111}, "EEGNet + Euclidean alignment (split_fm_lco)": {"seen": 0.513, "new": 0.115}, "TSception + Euclidean alignment (split_fm_lco)": {"seen": 0.247, "new": 0.13}, "Differential entropy + z-score (split_fm_lco)": {"seen": 0.27, "new": 0.145}, "REVE (lnso10_lco)": {"seen": 0.56, "new": 0.132}, "CBraMod (LoRA) (lnso10_lco)": {"seen": 0.696, "new": 0.124}, "CBraMod (lnso10_lco)": {"seen": 0.732, "new": 0.116}, "TSception + Euclidean alignment (lnso10_lco)": {"seen": 0.281, "new": 0.145}, "Differential entropy + z-score (lnso10_lco)": {"seen": 0.323, "new": 0.166}}`

<a id="f2"></a>

## F2 — Accuratezza con clip condivise contro accuratezza su clip nuove

File: [`figures/fig02_shared_vs_new_clip_accuracy.pdf`](fig02_shared_vs_new_clip_accuracy.pdf), [`figures/fig02_shared_vs_new_clip_accuracy.png`](fig02_shared_vs_new_clip_accuracy.png)

![F2](fig02_shared_vs_new_clip_accuracy.png)

- Sezione della tesi: 4.2 Generalizzazione a clip nuove
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `745d55d4-results_nbL_reve_2.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Protocolli: asse x **split FM** (`split_fm`, tutte le 28 clip in training e in test, 23 soggetti di test); asse y clip nuove del **leave-clip-out** (`split_fm_lco`, stessi soggetti). Un punto per modello, numerato accanto al punto con il nome in legenda; colori per famiglia. Il valore x di REVE (0.420) è la BA di split FM, diverso dalle 'clip viste' del leave-clip-out di F1 (0.449). La correlazione tra le due misure riassume il rovesciamento.

Numeri principali: `{"r": -0.667, "Differential entropy": {"shared": 0.185, "new": 0.12}, "Differential entropy + z-score": {"shared": 0.232, "new": 0.145}, "TSception + Euclidean alignment": {"shared": 0.212, "new": 0.13}, "TSception + Euclidean alignment (10-s windows)": {"shared": 0.214, "new": 0.143}, "EEGNet": {"shared": 0.257, "new": 0.118}, "EEGNet + Euclidean alignment": {"shared": 0.455, "new": 0.115}, "CBraMod": {"shared": 0.558, "new": 0.111}, "CBraMod (LoRA)": {"shared": 0.557, "new": 0.112}, "REVE": {"shared": 0.42, "new": 0.128}}`

<a id="f3"></a>

## F3 — Di cosa è fatta l'accuratezza sopra il caso

File: [`figures/fig03_accuracy_decomposition.pdf`](fig03_accuracy_decomposition.pdf), [`figures/fig03_accuracy_decomposition.png`](fig03_accuracy_decomposition.png)

![F3](fig03_accuracy_decomposition.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `745d55d4-results_nbL_reve_2.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Per modello, in punti di BA sopra il caso: memorizzazione della clip (clip viste con label permutate a livello di clip), guadagno emotivo sulle clip viste (label vere meno permutate) e generalizzazione alle clip nuove. Leave-clip-out su split FM, modelli con run permutate.

Numeri principali: `{"Differential entropy + z-score": {"memorization": 13.0, "emotion_gain_seen": 2.9, "new_clips_above_chance": 3.4}, "TSception + Euclidean alignment": {"memorization": 14.2, "emotion_gain_seen": -0.6, "new_clips_above_chance": 1.8}, "TSception + Euclidean alignment (10-s windows)": {"memorization": 12.0, "emotion_gain_seen": 0.2, "new_clips_above_chance": 3.2}, "EEGNet + Euclidean alignment": {"memorization": 38.0, "emotion_gain_seen": 2.2, "new_clips_above_chance": 0.4}, "CBraMod (LoRA)": {"memorization": 44.5, "emotion_gain_seen": 0.3, "new_clips_above_chance": 0.1}, "REVE": {"memorization": 34.1, "emotion_gain_seen": -0.3, "new_clips_above_chance": 1.6}}`

<a id="f4"></a>

## F4 — L'impronta lenta: curva del passa-alto e bande

File: [`figures/fig04_slow_activity_highpass.pdf`](fig04_slow_activity_highpass.pdf), [`figures/fig04_slow_activity_highpass.png`](fig04_slow_activity_highpass.png)

![F4](fig04_slow_activity_highpass.png)

- Sezione della tesi: 4.4 Origine dell'impronta della clip (bande e finestre)
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

A sinistra BA su split FM (clip condivise) al crescere della soglia del passa-alto; a destra banda piena, solo 0-4 Hz, solo 4-47 Hz e sotto 30 Hz. L'accuratezza dei modelli accurati sta sotto 4 Hz, in gran parte sotto 1 Hz; sopra 30 Hz (EMG) non serve.

Numeri principali: `{"CBraMod (LoRA)": {"highpass_0Hz": 0.557, "highpass_1Hz": 0.259, "highpass_2Hz": 0.201, "highpass_4Hz": 0.177, "base": 0.557, "bp0-4": 0.576, "bp4-47": 0.177, "bp0-30": 0.567}, "EEGNet + Euclidean alignment": {"highpass_0Hz": 0.455, "highpass_1Hz": 0.371, "highpass_2Hz": 0.309, "highpass_4Hz": 0.273, "base": 0.455, "bp0-4": 0.45, "bp4-47": 0.273, "bp0-30": 0.465}, "TSception + Euclidean alignment": {"highpass_0Hz": 0.212, "highpass_1Hz": 0.216, "highpass_2Hz": 0.207, "highpass_4Hz": 0.195, "base": 0.212, "bp0-4": 0.211, "bp4-47": 0.195, "bp0-30": 0.227}}`

<a id="f5"></a>

## F5 — Clip nuove: distribuzione per soggetto

File: [`figures/fig05_new_clips_per_subject.pdf`](fig05_new_clips_per_subject.pdf), [`figures/fig05_new_clips_per_subject.png`](fig05_new_clips_per_subject.png)

![F5](fig05_new_clips_per_subject.png)

- Sezione della tesi: 4.2 Generalizzazione a clip nuove
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `745d55d4-results_nbL_reve_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

BA sulle clip nuove per ciascuno dei 123 soggetti (leave-clip-out con 10 fold di soggetti), con box plot e quota di soggetti sopra il caso.

Numeri principali: `{"Differential entropy + z-score": {"mean": 0.166, "frac_above_chance": 0.829, "n": 123}, "TSception + Euclidean alignment": {"mean": 0.145, "frac_above_chance": 0.854, "n": 123}, "REVE": {"mean": 0.132, "frac_above_chance": 0.724, "n": 123}, "CBraMod (LoRA)": {"mean": 0.124, "frac_above_chance": 0.602, "n": 123}, "CBraMod": {"mean": 0.116, "frac_above_chance": 0.537, "n": 123}}`

<a id="f5_seen"></a>

## F5_seen — Clip viste: distribuzione per soggetto

File: [`figures/fig05_seen_clips_per_subject.pdf`](fig05_seen_clips_per_subject.pdf), [`figures/fig05_seen_clips_per_subject.png`](fig05_seen_clips_per_subject.png)

![F5_seen](fig05_seen_clips_per_subject.png)

- Sezione della tesi: 4.2 Generalizzazione a clip nuove
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `745d55d4-results_nbL_reve_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

BA sulle clip viste in training (stessi soggetti di test, leave-clip-out con 10 fold di soggetti) per ciascuno dei 123 soggetti, con box plot e quota di soggetti sopra il caso; compagna di F5.

Numeri principali: `{"Differential entropy + z-score": {"mean": 0.323, "frac_above_chance": 0.992, "n": 123}, "TSception + Euclidean alignment": {"mean": 0.281, "frac_above_chance": 1.0, "n": 123}, "REVE": {"mean": 0.56, "frac_above_chance": 1.0, "n": 123}, "CBraMod (LoRA)": {"mean": 0.696, "frac_above_chance": 0.992, "n": 123}, "CBraMod": {"mean": 0.732, "frac_above_chance": 1.0, "n": 123}}`

<a id="f6"></a>

## F6 — Forest plot delle ipotesi (prima e seconda famiglia)

File: [`figures/fig06_hypotheses_forest_plot.pdf`](fig06_hypotheses_forest_plot.pdf), [`figures/fig06_hypotheses_forest_plot.png`](fig06_hypotheses_forest_plot.png)

![F6](fig06_hypotheses_forest_plot.png)

- Sezione della tesi: 4.6 Ipotesi pre-registrate
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, F, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `1f5c46e0-results_nbF_ricetta_pretraining_1.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `745d55d4-results_nbL_reve_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fa6dd679-results_nbF_ricetta_pretraining.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Effetto di ogni ipotesi in punti di BA con IC al 95%; marcatore pieno = significativo dopo Holm (correzione separata per ciascun gruppo di quattro). In blu le ipotesi principali pre-registrate (H1 pretraining di CBraMod, H2 allineamento euclideo di TSception, H3 vantaggio sulle clip viste oltre la memorizzazione, H4 canali di bordo contro canali casuali); in arancione quelle aggiunte dopo (S1 pretraining sulle clip nuove, S2 CBraMod a due fasi sopra il caso sulle nuove, S3 REVE sopra il caso sulle nuove, S4 REVE dipende dal contenuto fuori 4-30 Hz). Nella figura le ipotesi sono indicate per esteso, senza sigle.

Numeri principali: `{"S4_reve_fuori_4_30Hz": {"diff_points": 21.53, "ci95": [18.6, 24.22], "p_holm": 4.76837158203125e-07}, "S3_reve_nonviste_vs_caso": {"diff_points": 1.65, "ci95": [0.38, 2.93], "p_holm": 0.04620703658057339}, "S2_cbramod_dueFasi_nonviste_vs_caso": {"diff_points": 0.39, "ci95": [-0.47, 1.29], "p_holm": 0.18476745499062686}, "S1_pretraining_nonviste": {"diff_points": -1.2, "ci95": [-2.36, -0.01], "p_holm": 0.13007259368896484}, "H4_emg_vs_controllo": {"diff_points": 1.99, "ci95": [0.67, 3.23], "p_holm": 0.022356033325195312}, "H3_delta_stim_size_corr": {"diff_points": 2.23, "ci95": [0.81, 3.72], "p_holm": 0.022356033325195312}, "H2_allineamento": {"diff_points": 8.42, "ci95": [6.45, 10.46], "p_holm": 1.9073486328125e-06}, "H1_pretraining": {"diff_points": 0.81, "ci95": [-0.61, 2.21], "p_holm": 0.21228693977949908}}`

<a id="f7"></a>

## F7 — Pretraining: interazione clip viste x clip nuove

File: [`figures/fig07_pretraining_seen_vs_new.pdf`](fig07_pretraining_seen_vs_new.pdf), [`figures/fig07_pretraining_seen_vs_new.png`](fig07_pretraining_seen_vs_new.png)

![F7](fig07_pretraining_seen_vs_new.png)

- Sezione della tesi: 4.5 Pretraining e allineamento per soggetto
- Stato: **definitiva**
- Fonte dei numeri: notebook B, C, D, F; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `1f5c46e0-results_nbF_ricetta_pretraining_1.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `7fd16747-results_rotation_nbD_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fa6dd679-results_nbF_ricetta_pretraining.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

CBraMod pre-addestrato (ricetta ufficiale) contro da zero (ricetta con warm-up, scelte in validation), leave-clip-out su split FM: differenza appaiata sulle clip viste e sulle nuove.

Numeri principali: `{"seen": 1.89, "new": -1.2, "p_seen": 0.02332472801208496, "p_new": 0.06503629684448242}`

<a id="f8"></a>

## F8 — Effetto dell'allineamento per soggetto per famiglia di modelli

File: [`figures/fig08_alignment_effect.pdf`](fig08_alignment_effect.pdf), [`figures/fig08_alignment_effect.png`](fig08_alignment_effect.png)

![F8](fig08_alignment_effect.png)

- Sezione della tesi: 4.5 Pretraining e allineamento per soggetto
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, G, L; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `11460f02-results_nbG_reve.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `745d55d4-results_nbL_reve_2.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `cdd42114-results_nbG_reve_1.zip`, `dd043cc7-results_account1_nbA_2.zip`, `ddd5fed5-results_nbG_reve_5.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Differenza appaiata (allineato meno non allineato) su split FM, con IC al 95%: EA e z-score per soggetto su feature, modelli compatti e CBraMod.

Numeri principali: `{"REVE: Euclidean alignment": {"diff_points": -10.15, "p": 2.384185791015625e-07}, "REVE: per-subject z-score": {"diff_points": -1.03, "p": 0.3294053077697754}, "CBraMod: Euclidean alignment": {"diff_points": -16.01, "p": 2.384185791015625e-07}, "CBraMod: per-subject z-score": {"diff_points": -1.72, "p": 0.052229881286621094}, "EEGNet: Euclidean alignment": {"diff_points": 19.8, "p": 2.384185791015625e-07}, "TSception: Euclidean alignment": {"diff_points": 8.42, "p": 4.76837158203125e-07}, "Differential entropy: per-subject z-score": {"diff_points": 4.68, "p": 0.004046094748723528}}`

<a id="f9"></a>

## F9 — Scala dei protocolli di valutazione

File: [`figures/fig09_protocol_ladder.pdf`](fig09_protocol_ladder.pdf), [`figures/fig09_protocol_ladder.png`](fig09_protocol_ladder.png)

![F9](fig09_protocol_ladder.png)

- Sezione della tesi: 4.1 Protocolli di valutazione e accuratezza riportata
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, K; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0a581a1e-results_nbK_confronti.zip`, `0be26af3-results_account3_nbC_2.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

BA dello stesso modello con tre protocolli: finestre diverse dello stesso soggetto e della stessa clip (entro soggetto), altri soggetti con clip condivise (split FM), altri soggetti con clip nuove (leave-clip-out). 23 soggetti di test.

Numeri principali: `{"Differential entropy + z-score": {"split_fm_within": 0.275, "split_fm": 0.232, "split_fm_lco": 0.145}, "TSception + Euclidean alignment (10-s windows)": {"split_fm_within": 0.308, "split_fm": 0.214, "split_fm_lco": 0.143}, "EEGNet + Euclidean alignment": {"split_fm_within": 0.457, "split_fm": 0.455, "split_fm_lco": 0.115}, "CBraMod": {"split_fm_within": 0.573, "split_fm": 0.558, "split_fm_lco": 0.111}}`

<a id="f10"></a>

## F10 — Riconoscimento della clip contro riconoscimento dell'emozione

File: [`figures/fig10_clip_identity_vs_emotion.pdf`](fig10_clip_identity_vs_emotion.pdf), [`figures/fig10_clip_identity_vs_emotion.png`](fig10_clip_identity_vs_emotion.png)

![F10](fig10_clip_identity_vs_emotion.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, K; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0a581a1e-results_nbK_confronti.zip`, `0be26af3-results_account3_nbC_2.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Asse x: BA nel riconoscere quale delle 28 clip si sta guardando (soggetti di test di split FM); asse y: BA sulle emozioni con clip viste. Un punto per modello.

Numeri principali: `{"Differential entropy + z-score": {"clip_identity_ba": 0.174, "emotion_seen_ba": 0.27}, "TSception + Euclidean alignment (10-s windows)": {"clip_identity_ba": 0.141, "emotion_seen_ba": 0.234}, "EEGNet + Euclidean alignment": {"clip_identity_ba": 0.515, "emotion_seen_ba": 0.513}, "CBraMod": {"clip_identity_ba": 0.598, "emotion_seen_ba": 0.588}, "TSception + Euclidean alignment": {"clip_identity_ba": 0.144, "emotion_seen_ba": 0.247}, "REVE": {"clip_identity_ba": 0.414, "emotion_seen_ba": 0.449}}`

<a id="f13"></a>

## F13 — Lunghezza della finestra: clip viste e clip nuove

File: [`figures/fig13_window_length.pdf`](fig13_window_length.pdf), [`figures/fig13_window_length.png`](fig13_window_length.png)

![F13](fig13_window_length.png)

- Sezione della tesi: 4.4 Origine dell'impronta della clip (bande e finestre)
- Stato: **definitiva**
- Fonte dei numeri: notebook A, B, C, D, E, K; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0a581a1e-results_nbK_confronti.zip`, `0be26af3-results_account3_nbC_2.zip`, `28180021-results_account3_nbE_3.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `e540bc51-results_account3_nbE.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

BA nel leave-clip-out su split FM con finestre da 2, 4 e 10 s, clip viste e clip nuove.

Numeri principali: `{"Differential entropy + z-score": {"seen": {"2s": 0.206, "4s": 0.238, "10s": 0.27}, "unseen": {"2s": 0.138, "4s": 0.142, "10s": 0.145}}, "TSception + Euclidean alignment (10-s windows)": {"seen": {"2s": 0.195, "4s": 0.214, "10s": 0.234}, "unseen": {"2s": 0.13, "4s": 0.135, "10s": 0.143}}, "CBraMod": {"seen": {"4s": 0.362, "10s": 0.588}, "unseen": {"4s": 0.11, "10s": 0.111}}}`

<a id="f12"></a>

## F12 — Voti: varianza della clip, del soggetto e individuale

File: [`figures/fig12_rating_variance_components.pdf`](fig12_rating_variance_components.pdf), [`figures/fig12_rating_variance_components.png`](fig12_rating_variance_components.png)

![F12](fig12_rating_variance_components.png)

- Sezione della tesi: 5.1 Voti dei soggetti: componente della clip e componente individuale
- Stato: **definitiva**
- Fonte dei numeri: notebook H, I; input `13da8c9b-results_nbH_selfreport_feature_3.zip`, `24bea583-results_nbI_selfreport_cbramod.zip`, `2a7f1b9e-results_nbH_selfreport_feature.zip`, `03cb4b07-results_nbI_selfreport_cbramod_3.zip`, `1c5bda8c-results_nbI_selfreport_cbramod_4.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Per ogni item dei voti, quota di varianza attribuita alla clip, al soggetto e all'interazione soggetto x clip (componente individuale), da ANOVA a due vie a effetti casuali. Senza ripetizioni dello stesso voto l'interazione contiene anche il rumore di misura: è un tetto della componente individuale.

Numeri principali: `{"joy": {"clip": 51.9, "subject": 12.2, "individual": 35.9, "icc2k": 0.993}, "tenderness": {"clip": 45.0, "subject": 13.5, "individual": 41.5, "icc2k": 0.99}, "inspiration": {"clip": 42.1, "subject": 16.4, "individual": 41.5, "icc2k": 0.989}, "amusement": {"clip": 44.1, "subject": 17.3, "individual": 38.6, "icc2k": 0.99}, "anger": {"clip": 47.1, "subject": 13.8, "individual": 39.1, "icc2k": 0.991}, "disgust": {"clip": 49.7, "subject": 9.5, "individual": 40.8, "icc2k": 0.992}, "fear": {"clip": 43.5, "subject": 13.7, "individual": 42.8, "icc2k": 0.99}, "sadness": {"clip": 45.2, "subject": 11.7, "individual": 43.0, "icc2k": 0.99}, "arousal": {"clip": 23.4, "subject": 19.0, "individual": 57.6, "icc2k": 0.974}, "valence": {"clip": 42.3, "subject": 8.4, "individual": 49.3, "icc2k": 0.989}, "familiarity": {"clip": 22.5, "subject": 19.0, "individual": 58.5, "icc2k": 0.973}, "liking": {"clip": 41.2, "subject": 8.5, "individual": 50.3, "icc2k": 0.989}}`

<a id="f11a"></a>

## F11a — Heatmap clip x finestra, Differential entropy + z-score

File: [`figures/fig11_heatmap_clip_window_de_asym_lr_zsub.pdf`](fig11_heatmap_clip_window_de_asym_lr_zsub.pdf), [`figures/fig11_heatmap_clip_window_de_asym_lr_zsub.png`](fig11_heatmap_clip_window_de_asym_lr_zsub.png)

![F11a](fig11_heatmap_clip_window_de_asym_lr_zsub.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, D; input `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (lnso10_lco, 30 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 32.9, "new_mean_pct": 16.8, "by_window_pct": {"seen": [32.0, 33.9, 32.8], "new": [17.6, 17.4, 15.3]}, "best_new_clips": ["Disgust 1", "Disgust 2", "Neutral 2"]}`

<a id="f11b"></a>

## F11b — Heatmap clip x finestra, CBraMod (LoRA)

File: [`figures/fig11_heatmap_clip_window_cbramod_lora_r2.pdf`](fig11_heatmap_clip_window_cbramod_lora_r2.pdf), [`figures/fig11_heatmap_clip_window_cbramod_lora_r2.png`](fig11_heatmap_clip_window_cbramod_lora_r2.png)

![F11b](fig11_heatmap_clip_window_cbramod_lora_r2.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook B, C, D; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `7fd16747-results_rotation_nbD_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (lnso10_lco, 30 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 69.2, "new_mean_pct": 12.7, "by_window_pct": {"seen": [68.4, 70.8, 68.2], "new": [12.0, 13.0, 12.9]}, "best_new_clips": ["Neutral 3", "Neutral 2", "Neutral 4"]}`

<a id="f11c"></a>

## F11c — Heatmap clip x finestra, TSception + Euclidean alignment

File: [`figures/fig11_heatmap_clip_window_tsception_ea.pdf`](fig11_heatmap_clip_window_tsception_ea.pdf), [`figures/fig11_heatmap_clip_window_tsception_ea.png`](fig11_heatmap_clip_window_tsception_ea.png)

![F11c](fig11_heatmap_clip_window_tsception_ea.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, D; input `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 5 finestre da 6 s (colonne); a sinistra clip viste in training, a destra clip nuove (lnso10_lco, 90 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 28.2, "new_mean_pct": 14.7, "by_window_pct": {"seen": [26.6, 29.8, 30.2, 28.1, 26.4], "new": [14.8, 15.2, 15.4, 14.0, 14.4]}, "best_new_clips": ["Disgust 3", "Disgust 2", "Disgust 1"]}`

<a id="f11d"></a>

## F11d — Heatmap clip x finestra, CBraMod

File: [`figures/fig11_heatmap_clip_window_cbramod_ft_official.pdf`](fig11_heatmap_clip_window_cbramod_ft_official.pdf), [`figures/fig11_heatmap_clip_window_cbramod_ft_official.png`](fig11_heatmap_clip_window_cbramod_ft_official.png)

![F11d](fig11_heatmap_clip_window_cbramod_ft_official.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook B, C, D; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `7fd16747-results_rotation_nbD_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (lnso10_lco, 30 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 73.2, "new_mean_pct": 12.1, "by_window_pct": {"seen": [73.1, 74.9, 71.5], "new": [12.3, 11.9, 12.2]}, "best_new_clips": ["Neutral 3", "Neutral 4", "Neutral 2"]}`

<a id="f11e"></a>

## F11e — Heatmap clip x finestra, EEGNet + Euclidean alignment

File: [`figures/fig11_heatmap_clip_window_eegnet_lawhern_ea.pdf`](fig11_heatmap_clip_window_eegnet_lawhern_ea.pdf), [`figures/fig11_heatmap_clip_window_eegnet_lawhern_ea.png`](fig11_heatmap_clip_window_eegnet_lawhern_ea.png)

![F11e](fig11_heatmap_clip_window_eegnet_lawhern_ea.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook E; input `28180021-results_account3_nbE_3.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `e540bc51-results_account3_nbE.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (split_fm_lco, 9 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 51.1, "new_mean_pct": 11.7, "by_window_pct": {"seen": [51.1, 52.8, 49.3], "new": [11.0, 12.2, 12.0]}, "best_new_clips": ["Sadness 1", "Disgust 1", "Neutral 2"]}`

<a id="f11f"></a>

## F11f — Heatmap clip x finestra, TSception + Euclidean alignment (10-s windows)

File: [`figures/fig11_heatmap_clip_window_tsception_ding_ea.pdf`](fig11_heatmap_clip_window_tsception_ding_ea.pdf), [`figures/fig11_heatmap_clip_window_tsception_ding_ea.png`](fig11_heatmap_clip_window_tsception_ding_ea.png)

![F11f](fig11_heatmap_clip_window_tsception_ding_ea.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook E; input `28180021-results_account3_nbE_3.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `e540bc51-results_account3_nbE.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (split_fm_lco, 9 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 23.6, "new_mean_pct": 14.4, "by_window_pct": {"seen": [22.9, 24.7, 23.1], "new": [14.9, 15.2, 13.1]}, "best_new_clips": ["Disgust 3", "Neutral 2", "Tenderness 2"]}`

<a id="f11g"></a>

## F11g — Heatmap clip x finestra, REVE

File: [`figures/fig11_heatmap_clip_window_reve_base.pdf`](fig11_heatmap_clip_window_reve_base.pdf), [`figures/fig11_heatmap_clip_window_reve_base.png`](fig11_heatmap_clip_window_reve_base.png)

![F11g](fig11_heatmap_clip_window_reve_base.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook G, L; input `11460f02-results_nbG_reve.zip`, `745d55d4-results_nbL_reve_2.zip`, `cdd42114-results_nbG_reve_1.zip`, `ddd5fed5-results_nbG_reve_5.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Percentuale di finestre classificate correttamente, media sui soggetti, per ognuna delle 28 clip (righe, per categoria) e delle 3 finestre da 10 s (colonne); a sinistra clip viste in training, a destra clip nuove (split_fm_lco, 9 job). Bianco = caso.

Numeri principali: `{"seen_mean_pct": 44.4, "new_mean_pct": 13.1, "by_window_pct": {"seen": [44.7, 44.7, 43.9], "new": [12.1, 12.9, 14.3]}, "best_new_clips": ["Disgust 3", "Disgust 1", "Sadness 1"]}`

<a id="cma"></a>

## CMa — Matrici di confusione, Differential entropy + z-score

File: [`figures/fig_confusion_de_asym_lr_zsub.pdf`](fig_confusion_de_asym_lr_zsub.pdf), [`figures/fig_confusion_de_asym_lr_zsub.png`](fig_confusion_de_asym_lr_zsub.png)

![CMa](fig_confusion_de_asym_lr_zsub.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, D; input `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (lnso10_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 32.5, "per_class_recall_pct": {"Anger": 30.1, "Disgust": 49.8, "Fear": 31.7, "Sadness": 23.0, "Neutral": 43.8, "Amusement": 39.9, "Inspiration": 15.0, "Joy": 19.1, "Tenderness": 39.9}}, "unseen": {"diag_mean_pct": 16.3, "per_class_recall_pct": {"Anger": 7.1, "Disgust": 37.9, "Fear": 14.5, "Sadness": 8.6, "Neutral": 29.8, "Amusement": 19.5, "Inspiration": 5.9, "Joy": 6.1, "Tenderness": 17.1}}}`

<a id="cmb"></a>

## CMb — Matrici di confusione, TSception + Euclidean alignment

File: [`figures/fig_confusion_tsception_ea.pdf`](fig_confusion_tsception_ea.pdf), [`figures/fig_confusion_tsception_ea.png`](fig_confusion_tsception_ea.png)

![CMb](fig_confusion_tsception_ea.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook A, D; input `69469c2c-results_account1_nbA_1.zip`, `6d21ce9f-results_account1_nbA.zip`, `7fd16747-results_rotation_nbD_3.zip`, `aead8b57-results_account1_nbA_4.zip`, `b1b644ab-results_account1_nbA_3.zip`, `c445a764-results_account1_nbA_3.zip`, `dd043cc7-results_account1_nbA_2.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (lnso10_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 28.1, "per_class_recall_pct": {"Anger": 25.0, "Disgust": 45.0, "Fear": 26.2, "Sadness": 18.5, "Neutral": 30.8, "Amusement": 38.0, "Inspiration": 13.2, "Joy": 18.5, "Tenderness": 38.2}}, "unseen": {"diag_mean_pct": 14.4, "per_class_recall_pct": {"Anger": 6.6, "Disgust": 32.5, "Fear": 10.1, "Sadness": 7.9, "Neutral": 22.7, "Amusement": 19.8, "Inspiration": 4.2, "Joy": 9.1, "Tenderness": 17.0}}}`

<a id="cmc"></a>

## CMc — Matrici di confusione, CBraMod (LoRA)

File: [`figures/fig_confusion_cbramod_lora_r2.pdf`](fig_confusion_cbramod_lora_r2.pdf), [`figures/fig_confusion_cbramod_lora_r2.png`](fig_confusion_cbramod_lora_r2.png)

![CMc](fig_confusion_cbramod_lora_r2.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook B, C, D; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `7fd16747-results_rotation_nbD_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (lnso10_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 69.7, "per_class_recall_pct": {"Anger": 71.2, "Disgust": 68.5, "Fear": 74.5, "Sadness": 51.5, "Neutral": 54.6, "Amusement": 78.8, "Inspiration": 72.2, "Joy": 78.0, "Tenderness": 78.0}}, "unseen": {"diag_mean_pct": 12.3, "per_class_recall_pct": {"Anger": 13.8, "Disgust": 14.9, "Fear": 9.6, "Sadness": 13.3, "Neutral": 21.5, "Amusement": 13.1, "Inspiration": 7.9, "Joy": 10.8, "Tenderness": 6.1}}}`

<a id="cmd"></a>

## CMd — Matrici di confusione, EEGNet + Euclidean alignment

File: [`figures/fig_confusion_eegnet_lawhern_ea.pdf`](fig_confusion_eegnet_lawhern_ea.pdf), [`figures/fig_confusion_eegnet_lawhern_ea.png`](fig_confusion_eegnet_lawhern_ea.png)

![CMd](fig_confusion_eegnet_lawhern_ea.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook E; input `28180021-results_account3_nbE_3.zip`, `6df6e247-results_account3_nbE_1.zip`, `78082f45-results_account3_nbE_2.zip`, `e540bc51-results_account3_nbE.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (split_fm_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 51.5, "per_class_recall_pct": {"Anger": 45.3, "Disgust": 47.4, "Fear": 59.5, "Sadness": 43.8, "Neutral": 41.1, "Amusement": 60.9, "Inspiration": 57.1, "Joy": 52.3, "Tenderness": 55.8}}, "unseen": {"diag_mean_pct": 11.4, "per_class_recall_pct": {"Anger": 7.1, "Disgust": 17.1, "Fear": 7.9, "Sadness": 15.0, "Neutral": 19.7, "Amusement": 13.8, "Inspiration": 7.6, "Joy": 8.1, "Tenderness": 6.6}}}`

<a id="cme"></a>

## CMe — Matrici di confusione, CBraMod

File: [`figures/fig_confusion_cbramod_ft_official.pdf`](fig_confusion_cbramod_ft_official.pdf), [`figures/fig_confusion_cbramod_ft_official.png`](fig_confusion_cbramod_ft_official.png)

![CMe](fig_confusion_cbramod_ft_official.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook B, C, D; input `032143a5-results_account2_nbB_6.zip`, `03319853-results_account2_nbB_5.zip`, `0602c72e-results_account2_nbB_2.zip`, `0be26af3-results_account3_nbC_2.zip`, `2d6d2a81-results_account3_nbC.zip`, `6214a785-results_account2_nbB_1.zip`, `7fd16747-results_rotation_nbD_3.zip`, `c24d3175-results_account2_nbB_3.zip`, `f2ceb877-results_account2_nbB.zip`, `f892e24a-results_rotation_nbD_2.zip`, `fea5b4fd-results_rotation_nbD_1.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (lnso10_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 73.4, "per_class_recall_pct": {"Anger": 74.9, "Disgust": 71.5, "Fear": 76.2, "Sadness": 59.9, "Neutral": 68.2, "Amusement": 77.8, "Inspiration": 74.2, "Joy": 79.6, "Tenderness": 78.2}}, "unseen": {"diag_mean_pct": 11.6, "per_class_recall_pct": {"Anger": 11.2, "Disgust": 11.6, "Fear": 7.0, "Sadness": 17.3, "Neutral": 27.9, "Amusement": 11.1, "Inspiration": 6.4, "Joy": 7.2, "Tenderness": 4.4}}}`

<a id="cmf"></a>

## CMf — Matrici di confusione, REVE

File: [`figures/fig_confusion_reve_base.pdf`](fig_confusion_reve_base.pdf), [`figures/fig_confusion_reve_base.png`](fig_confusion_reve_base.png)

![CMf](fig_confusion_reve_base.png)

- Sezione della tesi: 4.3 Memorizzazione dello stimolo
- Stato: **definitiva**
- Fonte dei numeri: notebook G, L; input `11460f02-results_nbG_reve.zip`, `745d55d4-results_nbL_reve_2.zip`, `cdd42114-results_nbG_reve_1.zip`, `ddd5fed5-results_nbG_reve_5.zip`; valori in `index.json`; codice `c2fa05b` (2026-12-17)

Matrici di confusione per finestra normalizzate per riga (% delle finestre della classe vera), clip viste a sinistra e clip nuove a destra (split_fm_lco, somma su fold e seed). La diagonale media è la recall media per classe.

Numeri principali: `{"seen": {"diag_mean_pct": 45.1, "per_class_recall_pct": {"Anger": 38.4, "Disgust": 48.0, "Fear": 52.3, "Sadness": 38.5, "Neutral": 32.2, "Amusement": 53.8, "Inspiration": 46.4, "Joy": 47.3, "Tenderness": 48.8}}, "unseen": {"diag_mean_pct": 12.6, "per_class_recall_pct": {"Anger": 6.4, "Disgust": 22.5, "Fear": 9.5, "Sadness": 16.3, "Neutral": 14.3, "Amusement": 16.7, "Inspiration": 7.2, "Joy": 11.0, "Tenderness": 9.7}}}`
