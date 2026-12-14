# Aggiunta al rapporto finale (tutti gli input, notebook W, X, Y, Z compresi)

## Clip nuove contro il caso: val2 (caso 0.500; Wilcoxon unilaterale, IC bootstrap)

- cbramod_ft_official [split_fm_lco]: BA 0.5489, sopra il caso +0.0489, IC95 [0.0266, 0.0721], p 0.000568, n 23, seed 3
- reve_base [split_fm_lco]: BA 0.5449, sopra il caso +0.0449, IC95 [0.0296, 0.0602], p 7.17e-05, n 23, seed 3
- de_asym_lr_zsub [split_fm_lco]: BA 0.5471, sopra il caso +0.0471, IC95 [0.0193, 0.0755], p 0.00443, n 23, seed 1
- de_asym_lr [split_fm_lco]: BA 0.5091, sopra il caso +0.0091, IC95 [-0.0121, 0.0302], p 0.3, n 23, seed 1
- tsception_ea [split_fm_lco]: BA 0.5147, sopra il caso +0.0147, IC95 [-0.0097, 0.0394], p 0.133, n 23, seed 3
- de_asym_lr_zsub [lnso10_lco]: BA 0.5575, sopra il caso +0.0575, IC95 [0.0444, 0.0707], p 1.03e-12, n 123, seed 1
- de_asym_lr [lnso10_lco]: BA 0.5315, sopra il caso +0.0315, IC95 [0.0204, 0.0426], p 5.78e-07, n 123, seed 1
- tsception_ea [lnso10_lco]: BA 0.5272, sopra il caso +0.0272, IC95 [0.0155, 0.0388], p 7.66e-06, n 123, seed 1
- appaiato de_asym_lr_zsub - cbramod_ft_official [split_fm_lco]: diff -0.0018, IC95 [-0.0306, 0.028], p 0.622 (bilaterale), n 23
- appaiato de_asym_lr_zsub - reve_base [split_fm_lco]: diff +0.0022, IC95 [-0.0296, 0.0354], p 0.846 (bilaterale), n 23
- appaiato cbramod_ft_official - reve_base [split_fm_lco]: diff +0.0040, IC95 [-0.0183, 0.0252], p 0.553 (bilaterale), n 23
- appaiato de_asym_lr_zsub - de_asym_lr [split_fm_lco]: diff +0.0380, IC95 [0.0127, 0.0622], p 0.0121 (bilaterale), n 23
- appaiato de_asym_lr_zsub - tsception_ea [split_fm_lco]: diff +0.0324, IC95 [0.0013, 0.0629], p 0.065 (bilaterale), n 23
- appaiato de_asym_lr_zsub - de_asym_lr [lnso10_lco]: diff +0.0260, IC95 [0.0136, 0.0393], p 0.000188 (bilaterale), n 123
- appaiato de_asym_lr_zsub - tsception_ea [lnso10_lco]: diff +0.0302, IC95 [0.0144, 0.0461], p 0.000899 (bilaterale), n 123

## Clip nuove contro il caso: emo9 (caso 0.111; Wilcoxon unilaterale, IC bootstrap)

- cbramod_ft_official [split_fm_lco]: BA 0.1106, sopra il caso -0.0005, IC95 [-0.0106, 0.009], p 0.47, n 23, seed 5
- cbramod_lora_r2 [split_fm_lco]: BA 0.1125, sopra il caso +0.0013, IC95 [-0.0079, 0.0105], p 0.47, n 23, seed 5
- reve_base [split_fm_lco]: BA 0.1276, sopra il caso +0.0165, IC95 [0.0038, 0.0293], p 0.0154, n 23, seed 3
- de_asym_lr_zsub [split_fm_lco]: BA 0.1449, sopra il caso +0.0338, IC95 [0.0158, 0.0521], p 0.00281, n 23, seed 1
- tsception_ea [split_fm_lco]: BA 0.1295, sopra il caso +0.0184, IC95 [0.007, 0.0303], p 0.00676, n 23, seed 5
- cbramod_ft_official [lnso10_lco]: BA 0.1163, sopra il caso +0.0052, IC95 [-0.0006, 0.0111], p 0.0483, n 123, seed 1
- cbramod_lora_r2 [lnso10_lco]: BA 0.1242, sopra il caso +0.0131, IC95 [0.0065, 0.0196], p 0.000111, n 123, seed 1
- reve_base [lnso10_lco]: BA 0.1324, sopra il caso +0.0213, IC95 [0.0155, 0.0271], p 4.34e-10, n 123, seed 1
- de_asym_lr_zsub [lnso10_lco]: BA 0.1659, sopra il caso +0.0548, IC95 [0.0467, 0.063], p 9.4e-19, n 123, seed 1
- tsception_ea [lnso10_lco]: BA 0.1451, sopra il caso +0.0340, IC95 [0.0285, 0.0395], p 1.21e-17, n 123, seed 3
- appaiato reve_base - cbramod_lora_r2 [split_fm_lco]: diff +0.0151, IC95 [0.0024, 0.0283], p 0.0415 (bilaterale), n 23
- appaiato de_asym_lr_zsub - cbramod_ft_official [split_fm_lco]: diff +0.0343, IC95 [0.0153, 0.0541], p 0.000849 (bilaterale), n 23
- appaiato de_asym_lr_zsub - reve_base [split_fm_lco]: diff +0.0174, IC95 [-0.0015, 0.0361], p 0.0918 (bilaterale), n 23
- appaiato de_asym_lr_zsub - cbramod_lora_r2 [split_fm_lco]: diff +0.0325, IC95 [0.0113, 0.0543], p 0.0214 (bilaterale), n 23
- appaiato tsception_ea - reve_base [split_fm_lco]: diff +0.0020, IC95 [-0.0126, 0.0158], p 0.687 (bilaterale), n 23
- appaiato reve_base - cbramod_ft_official [split_fm_lco]: diff +0.0169, IC95 [0.0009, 0.0336], p 0.17 (bilaterale), n 23
- appaiato cbramod_ft_official - cbramod_lora_r2 [split_fm_lco]: diff -0.0018, IC95 [-0.0116, 0.0079], p 0.731 (bilaterale), n 23
- appaiato reve_base - cbramod_lora_r2 [lnso10_lco]: diff +0.0082, IC95 [0.0005, 0.016], p 0.092 (bilaterale), n 123
- appaiato de_asym_lr_zsub - cbramod_ft_official [lnso10_lco]: diff +0.0496, IC95 [0.0399, 0.0593], p 1.83e-14 (bilaterale), n 123
- appaiato de_asym_lr_zsub - reve_base [lnso10_lco]: diff +0.0335, IC95 [0.0244, 0.0428], p 1.1e-09 (bilaterale), n 123
- appaiato de_asym_lr_zsub - cbramod_lora_r2 [lnso10_lco]: diff +0.0417, IC95 [0.0321, 0.0512], p 3e-12 (bilaterale), n 123
- appaiato tsception_ea - reve_base [lnso10_lco]: diff +0.0127, IC95 [0.0051, 0.0203], p 0.00136 (bilaterale), n 123
- appaiato reve_base - cbramod_ft_official [lnso10_lco]: diff +0.0161, IC95 [0.0089, 0.0234], p 8.65e-05 (bilaterale), n 123
- appaiato cbramod_ft_official - cbramod_lora_r2 [lnso10_lco]: diff -0.0079, IC95 [-0.0138, -0.0021], p 0.0123 (bilaterale), n 123

## Metriche confrontabili con i paper (split FM, 9 classi)

- cbramod_ft_official (Gate 1, 3 seed; paper CBraMod 0.5509): BA pooled per seed [0.5578, 0.5546, 0.5613], media 0.5579, sd 0.0034
- reve_base (Gate R2, seed 42-46; paper REVE 0.5646): BA pooled per seed [0.4318, 0.4309, 0.4018, 0.4, 0.4259], media 0.4181, sd 0.0159
- reve_base (R3, seed 42-51; paper REVE 0.5646): BA pooled per seed [0.4318, 0.4309, 0.4018, 0.4, 0.4259, 0.4313, 0.4199, 0.4194, 0.4287, 0.4151], media 0.4205, sd 0.0118

## Valori delle prime sessioni ricalcolati (notebook A-E)

### BA per configurazione

- logpower5_lr: split_fm/all 0.2002 [n 23, seed 1]; split_fm_lco/seen 0.2133 [n 23, seed 1]; split_fm_lco/unseen 0.1312 [n 23, seed 1] (sopra il caso diff +0.0201, IC95 [0.007, 0.0341], p 0.0121, unilaterale)
- de_asym_lr: split_fm/all 0.1852 [n 23, seed 1]; split_fm_lco/seen 0.1957 [n 23, seed 1]; split_fm_lco/unseen 0.1197 [n 23, seed 1] (sopra il caso diff +0.0086, IC95 [-0.0086, 0.0276], p 0.416, unilaterale)
- eegnet_noalign: split_fm/all 0.1312 [n 23, seed 5]
- eegnet_ea: split_fm/all 0.2290 [n 23, seed 5]; split_fm_lco/seen 0.2601 [n 23, seed 5]; split_fm_lco/unseen 0.1213 [n 23, seed 5] (sopra il caso diff +0.0102, IC95 [-0.0003, 0.021], p 0.0801, unilaterale)
- tsception_noalign: split_fm/all 0.1282 [n 23, seed 5]
- tsception_ea: split_fm/all 0.2124 [n 23, seed 5]; split_fm_lco/seen 0.2466 [n 23, seed 5]; split_fm_lco/unseen 0.1295 [n 23, seed 5] (sopra il caso diff +0.0184, IC95 [0.007, 0.0303], p 0.00676, unilaterale)
- tsception_ding: split_fm/all 0.1376 [n 23, seed 3]
- tsception_ding_ea: split_fm/all 0.2141 [n 23, seed 3]; split_fm_lco/seen 0.2337 [n 23, seed 3]; split_fm_lco/unseen 0.1427 [n 23, seed 3] (sopra il caso diff +0.0316, IC95 [0.0181, 0.045], p 0.000483, unilaterale)
- eegnet_lawhern: split_fm/all 0.2573 [n 23, seed 3]; split_fm_lco/seen 0.2424 [n 23, seed 3]; split_fm_lco/unseen 0.1180 [n 23, seed 3] (sopra il caso diff +0.0069, IC95 [-0.0034, 0.0171], p 0.137, unilaterale)
- eegnet_lawhern_ea: split_fm/all 0.4553 [n 23, seed 3]; split_fm_lco/seen 0.5132 [n 23, seed 3]; split_fm_lco/unseen 0.1149 [n 23, seed 3] (sopra il caso diff +0.0038, IC95 [-0.0053, 0.0123], p 0.158, unilaterale)
- eegnet_cbramod_recipe: split_fm/all 0.2215 [n 23, seed 3]; split_fm_lco/seen 0.2188 [n 23, seed 3]; split_fm_lco/unseen 0.1194 [n 23, seed 3] (sopra il caso diff +0.0083, IC95 [-0.0023, 0.0191], p 0.112, unilaterale)
- eegnet_lawhern_ea_w4: split_fm/all 0.2643 [n 23, seed 3]
- eegnet_lawhern_ea_long: split_fm/all 0.4549 [n 23, seed 3]

### Allineamento e BN-α (appaiati, split FM)

- eegnet_ea - eegnet_noalign: diff +0.0978, IC95 [0.0808, 0.1161], p 2.38e-07, n 23
- tsception_ea - tsception_noalign: diff +0.0842, IC95 [0.0645, 0.1046], p 4.77e-07, n 23
- tsception_ding_ea - tsception_ding: diff +0.0765, IC95 [0.053, 0.1007], p 1.03e-05, n 23
- eegnet_lawhern_ea - eegnet_lawhern: diff +0.1980, IC95 [0.1729, 0.2228], p 2.38e-07, n 23
- eegnet_lawhern - eegnet_cbramod_recipe: diff +0.0358, IC95 [0.0255, 0.0464], p 4.53e-06, n 23
- eegnet_lawhern_ea - eegnet_lawhern_ea_w4: diff +0.1909, IC95 [0.1643, 0.2157], p 2.38e-07, n 23
- tsception_ea_bnalpha (sessione, n0 scelto in validation) [split_fm/all]: 0.2348; contro tsception_ea: diff +0.0224, IC95 [0.0151, 0.0299], p 9.89e-05, n 23
- tsception_ea_bnalpha (sessione, n0 scelto in validation) [split_fm_lco/unseen]: 0.1389; contro tsception_ea: diff +0.0094, IC95 [0.0037, 0.0152], p 0.00345, n 23
- tsception_ea_bnalpha (sessione, n0 scelto in validation) [lnso10/all]: 0.2868; contro tsception_ea: diff +0.0276, IC95 [0.0233, 0.0318], p 1.13e-18, n 123
- tsception_ea_bnalpha (sessione, n0 scelto in validation) [lnso10_lco/unseen]: 0.1540; contro tsception_ea: diff +0.0089, IC95 [0.0054, 0.0125], p 1.56e-05, n 123
- eegnet_ea_bnalpha (sessione, n0 scelto in validation) [split_fm/all]: 0.2396; contro eegnet_ea: diff +0.0107, IC95 [0.0059, 0.0151], p 0.000866, n 23
- eegnet_ea_bnalpha (sessione, n0 scelto in validation) [split_fm_lco/unseen]: 0.1219; contro eegnet_ea: diff +0.0006, IC95 [-0.0045, 0.0058], p 0.917, n 23
- n0 scelto in validation (job su split FM): {'32': 28, '128': 14, '8': 46}

### Recall per classe nell'ablazione EMG (split FM, somma delle matrici di confusione dei seed)

- tsception_ea [base]: Anger 0.18, Disgust 0.29, Fear 0.19, Sadness 0.11, Neutral 0.22, Amusement 0.32, Inspiration 0.06, Joy 0.14, Tenderness 0.40
- tsception_ea [bp4-30]: Anger 0.17, Disgust 0.40, Fear 0.15, Sadness 0.07, Neutral 0.29, Amusement 0.28, Inspiration 0.04, Joy 0.08, Tenderness 0.42
- tsception_ea [bp4-30_noedge]: Anger 0.18, Disgust 0.37, Fear 0.15, Sadness 0.12, Neutral 0.35, Amusement 0.27, Inspiration 0.03, Joy 0.08, Tenderness 0.34
- cbramod_lora_r2 [base]: Anger 0.49, Disgust 0.58, Fear 0.72, Sadness 0.38, Neutral 0.42, Amusement 0.63, Inspiration 0.52, Joy 0.65, Tenderness 0.62
- cbramod_lora_r2 [bp4-30]: Anger 0.18, Disgust 0.31, Fear 0.16, Sadness 0.09, Neutral 0.17, Amusement 0.19, Inspiration 0.14, Joy 0.24, Tenderness 0.16
- cbramod_lora_r2 [bp4-30_noedge]: Anger 0.18, Disgust 0.10, Fear 0.14, Sadness 0.12, Neutral 0.12, Amusement 0.18, Inspiration 0.17, Joy 0.16, Tenderness 0.26

### Optuna (migliori trial, `pianob/hpo/best/`)

- cbramod_lora_r2: validation 0.6005, trial 21, completati 13, potati 18, parametri {'lr_head': 0.0008154651085285596, 'lr_lora': 0.0003078166541139131, 'lora_rank': 4, 'lora_dropout': 0.2708281123104386, 'weight_decay': 0.0034313566209118397, 'label_smoothing': 0.2, 'warmup_head_epochs': 3, 'head': 'all_patch_reps'}
- cbramod_twophase: validation 0.6068, trial 27, completati 16, potati 15, parametri {'head': 'flat_official', 'lp_epochs': 3, 'ft_epochs': 50, 'lr_head_lp': 0.002322504041186585, 'lr_backbone_ft': 9.846858230769367e-05, 'lr_head_ft': 0.0005344318145710877, 'warmup_frac': 0.05, 'label_smoothing': 0.1, 'dropout': 0.3222104032339131}
- eegnet_ea: validation 0.2729, trial 35, completati 20, potati 21, parametri {'lr': 0.002307285984914344, 'weight_decay': 0.0005711167027691999, 'dropout': 0.1105342297586926, 'F1': 8, 'D': 2, 'window_s': 4}
- tsception_ea: validation 0.2392, trial 50, completati 36, potati 25, parametri {'lr': 0.0021191427603596117, 'weight_decay': 0.000443130164060437, 'dropout': 0.4504366650214302, 'num_T': 9, 'num_S': 15, 'window_s': 6, 'label_smoothing': 0.2, 'batch_size': 32}

## Guadagno emotivo sulle clip viste (figura F3): BA viste - (memorizzazione + caso), Wilcoxon unilaterale > 0, IC bootstrap, Holm sui 6 modelli a 23 soggetti (2026-12-14)

- Differential entropy + z-score [split_fm_lco] n 23: +2.9 [+1.5, +4.3] p 0.00173 Holm 0.0104
- TSception + Euclidean alignment [split_fm_lco] n 23: -0.6 [-1.4, +0.2] p 0.951 Holm 1
- TSception + Euclidean alignment (10-s windows) [split_fm_lco] n 23: +0.2 [-1.3, +1.7] p 0.494 Holm 1
- EEGNet + Euclidean alignment [split_fm_lco] n 23: +2.2 [+0.6, +3.8] p 0.00894 Holm 0.0447
- CBraMod (LoRA) [split_fm_lco] n 23: +0.3 [-1.2, +1.6] p 0.343 Holm 1
- REVE [split_fm_lco] n 23: -0.3 [-2.0, +1.4] p 0.53 Holm 1
- Differential entropy + z-score [lnso10_lco] n 123: +4.2 [+3.6, +4.9] p 1.04e-18
- TSception + Euclidean alignment [lnso10_lco] n 123: +1.3 [+0.6, +2.0] p 0.00102
