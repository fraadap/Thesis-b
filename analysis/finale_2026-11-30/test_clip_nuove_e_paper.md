# Aggiunta al rapporto finale (2026-11-30, stessi input)

## Clip nuove contro il caso: val2 (caso 0.500; Wilcoxon unilaterale, IC bootstrap)

- cbramod_ft_official [split_fm_lco]: BA 0.5489, sopra il caso +0.0489, IC95 [0.0266, 0.0721], p 0.000568, n 23, seed 3
- reve_base [split_fm_lco]: BA 0.5449, sopra il caso +0.0449, IC95 [0.0296, 0.0602], p 7.17e-05, n 23, seed 3
- de_asym_lr_zsub [split_fm_lco]: BA 0.5471, sopra il caso +0.0471, IC95 [0.0193, 0.0755], p 0.00443, n 23, seed 1
- de_asym_lr [split_fm_lco]: BA 0.5091, sopra il caso +0.0091, IC95 [-0.0121, 0.0302], p 0.3, n 23, seed 1
- tsception_ea [split_fm_lco]: BA 0.5147, sopra il caso +0.0147, IC95 [-0.0097, 0.0394], p 0.133, n 23, seed 3
- de_asym_lr_zsub [lnso10_lco]: BA 0.5575, sopra il caso +0.0575, IC95 [0.0444, 0.0707], p 1.03e-12, n 123, seed 1
- appaiato de_asym_lr_zsub - cbramod_ft_official [split_fm_lco]: diff -0.0018, IC95 [-0.0306, 0.028], p 0.622 (bilaterale), n 23
- appaiato de_asym_lr_zsub - reve_base [split_fm_lco]: diff +0.0022, IC95 [-0.0296, 0.0354], p 0.846 (bilaterale), n 23
- appaiato cbramod_ft_official - reve_base [split_fm_lco]: diff +0.0040, IC95 [-0.0183, 0.0252], p 0.553 (bilaterale), n 23

## Clip nuove contro il caso: emo9 (caso 0.111; Wilcoxon unilaterale, IC bootstrap)

- cbramod_ft_official [split_fm_lco]: BA 0.1106, sopra il caso -0.0005, IC95 [-0.0106, 0.009], p 0.47, n 23, seed 5
- cbramod_lora_r2 [split_fm_lco]: BA 0.1125, sopra il caso +0.0013, IC95 [-0.0079, 0.0105], p 0.47, n 23, seed 5
- reve_base [split_fm_lco]: BA 0.1276, sopra il caso +0.0165, IC95 [0.0038, 0.0293], p 0.0154, n 23, seed 3
- de_asym_lr_zsub [split_fm_lco]: BA 0.1449, sopra il caso +0.0338, IC95 [0.0158, 0.0521], p 0.00281, n 23, seed 1
- tsception_ea [split_fm_lco]: BA 0.1295, sopra il caso +0.0184, IC95 [0.007, 0.0303], p 0.00676, n 23, seed 5
- cbramod_lora_r2 [lnso10_lco]: BA 0.1242, sopra il caso +0.0131, IC95 [0.0065, 0.0196], p 0.000111, n 123, seed 1
- de_asym_lr_zsub [lnso10_lco]: BA 0.1659, sopra il caso +0.0548, IC95 [0.0467, 0.063], p 9.4e-19, n 123, seed 1
- tsception_ea [lnso10_lco]: BA 0.1451, sopra il caso +0.0340, IC95 [0.0285, 0.0395], p 1.21e-17, n 123, seed 3
- appaiato reve_base - cbramod_lora_r2 [split_fm_lco]: diff +0.0151, IC95 [0.0024, 0.0283], p 0.0415 (bilaterale), n 23
- appaiato de_asym_lr_zsub - cbramod_ft_official [split_fm_lco]: diff +0.0343, IC95 [0.0153, 0.0541], p 0.000849 (bilaterale), n 23
- appaiato de_asym_lr_zsub - reve_base [split_fm_lco]: diff +0.0174, IC95 [-0.0015, 0.0361], p 0.0918 (bilaterale), n 23

## Metriche confrontabili con i paper (split FM, 9 classi)

- cbramod_ft_official (Gate 1, 3 seed; paper CBraMod 0.5509): BA pooled per seed [0.5578, 0.5546, 0.5613], media 0.5579, sd 0.0034
- reve_base (Gate R2, seed 42-46; paper REVE 0.5646): BA pooled per seed [0.4318, 0.4309, 0.4018, 0.4, 0.4259], media 0.4181, sd 0.0159
- reve_base (R3, seed 42-51; paper REVE 0.5646): BA pooled per seed [0.4318, 0.4309, 0.4018, 0.4, 0.4259, 0.4313, 0.4199, 0.4194, 0.4287, 0.4151], media 0.4205, sd 0.0118
