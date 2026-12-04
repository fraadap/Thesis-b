
## Sessione 03 — label da self-report

### Terza famiglia (Holm su 4, aggiunta successiva; DE + z-score, lnso10_lco, unilaterali)

- **T1_valenza_entro_clip_nonviste**: statistica +0.0293, p 0.0504, p Holm 0.151, IC incrociato [-0.03, 0.085]
- **T3_valenza_tra_clip_nonviste**: statistica +0.1587, p 0.221, p Holm 0.442, IC incrociato [-0.213, 0.559]
- **T2_arousal_entro_clip_nonviste**: statistica +0.0554, p 0.0006, p Holm 0.0024, IC incrociato [-0.003, 0.112]
- **T4_label_provata_vs_categoria_nonviste**: statistica -0.0393, p 1, p Holm 1

### Tabelle 2 x 2 (componente tra / entro clip x clip viste / non viste)

| modello | protocollo | target | variante | tra clip viste | tra clip non viste | entro clip viste (residui / entro clip) | entro clip non viste (residui / entro clip) | p non viste | tetto | permutato al training (entro clip, media) |
|---|---|---|---|---|---|---|---|---|---|---|
| cbramod_ft_official | lnso10_lco | sr_aro_bin | base | +0.898 | +0.194 | +0.012 / +0.004 | +0.040 / +0.030 | 0.01279744051189762 | 0.70 | — |
| cbramod_ft_official | lnso10_lco | sr_val_bin | base | +0.832 | +0.101 | +0.083 / +0.061 | +0.051 / +0.043 | 0.0021995600879824036 | 0.56 | — |
| cbramod_ft_official | split_fm | sr_aro_bin | base | +0.644 | — | +0.016 / +0.018 | — | — | 0.85 | — |
| cbramod_ft_official | split_fm | sr_val_bin | base | +0.701 | — | +0.088 / +0.054 | — | — | 0.88 | — |
| cbramod_ft_official | split_fm_lco | sr_aro_bin | base | +0.630 | +0.084 | +0.013 / +0.006 | +0.028 / +0.019 | 0.21275744851029793 | 0.85 | — |
| cbramod_ft_official | split_fm_lco | sr_aro_bin | perm0 | +0.535 | +0.126 | -0.041 / -0.049 | -0.008 / +0.012 | 0.5818836232753449 | 0.85 | — |
| cbramod_ft_official | split_fm_lco | sr_val_bin | base | +0.702 | +0.103 | +0.065 / +0.052 | +0.047 / +0.038 | 0.10977804439112178 | 0.88 | — |
| cbramod_ft_official | split_fm_lco | sr_val_bin | perm0 | +0.737 | +0.146 | +0.058 / +0.047 | +0.070 / +0.073 | 0.03999200159968006 | 0.88 | — |
| cbramod_scratch_ft_warmup | split_fm_lco | sr_val_bin | base | +0.677 | +0.061 | +0.050 / +0.035 | +0.017 / +0.027 | 0.2955408918216357 | 0.88 | — |
| de_asym_lr_zsub | lnso10 | sr_aro_bin | base | +0.673 | — | +0.060 / +0.061 | — | — | 0.70 | +0.035 |
| de_asym_lr_zsub | lnso10 | sr_val_bin | base | +0.546 | — | +0.040 / +0.036 | — | — | 0.56 | +0.021 |
| de_asym_lr_zsub | lnso10_lco | sr_aro_bin | base | +0.685 | +0.396 | +0.067 / +0.073 | +0.055 / +0.055 | 0.0005998800239952009 | 0.70 | +0.032 |
| de_asym_lr_zsub | lnso10_lco | sr_aro_res | base | +0.525 | +0.418 | +0.047 / +0.046 | +0.034 / +0.038 | 0.021795640871825634 | 0.70 | +0.006 |
| de_asym_lr_zsub | lnso10_lco | sr_fam_bin | base | +0.831 | +0.153 | +0.032 / +0.039 | -0.004 / +0.001 | 0.5832833433313337 | 0.74 | -0.003 |
| de_asym_lr_zsub | lnso10_lco | sr_lik_bin | base | +0.626 | +0.276 | +0.016 / +0.013 | +0.005 / +0.006 | 0.3889222155568886 | 0.56 | -0.002 |
| de_asym_lr_zsub | lnso10_lco | sr_val_bin | base | +0.641 | +0.159 | +0.049 / +0.044 | +0.029 / +0.021 | 0.05038992201559688 | 0.56 | +0.016 |
| de_asym_lr_zsub | lnso10_lco | sr_val_bin_strict | base | +0.637 | +0.183 | +0.048 / +0.046 | +0.032 / +0.025 | 0.036392721455708855 | 0.55 | +0.017 |
| de_asym_lr_zsub | lnso10_lco | sr_val_res | base | +0.588 | +0.258 | +0.023 / +0.022 | +0.001 / +0.003 | 0.4777044591081784 | 0.56 | -0.002 |
| de_asym_lr_zsub | split_fm | sr_aro_bin | base | +0.345 | — | +0.010 / -0.013 | — | — | 0.85 | +0.004 |
| de_asym_lr_zsub | split_fm | sr_val_bin | base | +0.546 | — | +0.069 / +0.010 | — | — | 0.88 | +0.005 |
| de_asym_lr_zsub | split_fm_lco | sr_aro_bin | base | +0.336 | +0.158 | -0.008 / -0.023 | +0.013 / +0.009 | 0.3775244951009798 | 0.85 | +0.003 |
| de_asym_lr_zsub | split_fm_lco | sr_aro_res | base | +0.247 | -0.021 | +0.034 / +0.020 | +0.050 / +0.049 | 0.11377724455108978 | 0.85 | +0.001 |
| de_asym_lr_zsub | split_fm_lco | sr_fam_bin | base | +0.690 | +0.184 | +0.091 / +0.133 | +0.052 / +0.065 | 0.09898020395920816 | 0.90 | +0.011 |
| de_asym_lr_zsub | split_fm_lco | sr_lik_bin | base | +0.609 | +0.297 | +0.035 / -0.004 | +0.007 / +0.014 | 0.4471105778844231 | 0.83 | -0.011 |
| de_asym_lr_zsub | split_fm_lco | sr_val_bin | base | +0.576 | +0.337 | +0.071 / +0.006 | +0.058 / +0.008 | 0.07998400319936012 | 0.88 | -0.021 |
| de_asym_lr_zsub | split_fm_lco | sr_val_bin_strict | base | +0.576 | +0.337 | +0.071 / +0.006 | +0.058 / +0.008 | 0.07998400319936012 | 0.88 | -0.016 |
| de_asym_lr_zsub | split_fm_lco | sr_val_bintr | base | +0.558 | +0.266 | +0.039 / +0.016 | +0.060 / +0.017 | 0.10277944411117776 | 0.88 | -0.014 |
| de_asym_lr_zsub | split_fm_lco | sr_val_res | base | -0.041 | +0.158 | +0.009 / +0.002 | -0.024 / +0.002 | 0.7162567486502699 | 0.88 | +0.001 |
| de_asym_lr_zsub_clipres | lnso10_lco | sr_aro_res | base | -0.009 | -0.032 | +0.041 / +0.042 | +0.046 / +0.039 | 0.002599480103979204 | 0.70 | -0.002 |
| de_asym_lr_zsub_clipres | lnso10_lco | sr_val_res | base | +0.030 | -0.018 | +0.025 / +0.016 | -0.005 / -0.005 | 0.6022795440911818 | 0.56 | -0.000 |
| de_asym_lr_zsub_clipres | split_fm_lco | sr_aro_res | base | +0.314 | -0.216 | +0.033 / +0.005 | +0.065 / +0.034 | 0.060587882423515295 | 0.85 | -0.022 |
| de_asym_lr_zsub_clipres | split_fm_lco | sr_val_res | base | -0.050 | +0.003 | -0.004 / -0.007 | +0.005 / +0.013 | 0.45030993801239755 | 0.88 | +0.010 |
| reve_base | split_fm | sr_aro_bin | base | +0.532 | — | -0.029 / -0.009 | — | — | 0.85 | — |
| reve_base | split_fm | sr_val_bin | base | +0.626 | — | +0.051 / +0.034 | — | — | 0.88 | — |
| reve_base | split_fm_lco | sr_aro_bin | base | +0.482 | +0.099 | -0.031 / -0.016 | -0.017 / -0.013 | 0.7838432313537292 | 0.85 | — |
| reve_base | split_fm_lco | sr_aro_bin | perm0 | +0.570 | +0.221 | +0.042 / +0.052 | -0.025 / -0.036 | 0.7190561887622475 | 0.85 | — |
| reve_base | split_fm_lco | sr_val_bin | base | +0.710 | -0.008 | +0.064 / +0.043 | +0.039 / +0.022 | 0.13017396520695862 | 0.88 | — |
| reve_base | split_fm_lco | sr_val_bin | perm0 | +0.685 | -0.106 | +0.088 / +0.046 | +0.054 / +0.021 | 0.08418316336732654 | 0.88 | — |
| tsception_ding_ea | lnso10_lco | sr_aro_bin | base | +0.673 | +0.377 | +0.039 / +0.055 | +0.009 / +0.018 | 0.29874025194961007 | 0.70 | — |
| tsception_ding_ea | lnso10_lco | sr_aro_bin | perm0 | +0.650 | +0.048 | +0.009 / +0.022 | -0.017 / +0.008 | 0.8244351129774046 | 0.70 | — |
| tsception_ding_ea | lnso10_lco | sr_aro_res | base | +0.356 | +0.340 | +0.055 / +0.054 | +0.019 / +0.012 | 0.1347730453909218 | 0.70 | — |
| tsception_ding_ea | lnso10_lco | sr_val_bin | base | +0.755 | +0.079 | +0.022 / +0.033 | +0.004 / +0.010 | 0.41311737652469505 | 0.56 | — |
| tsception_ding_ea | lnso10_lco | sr_val_bin | perm0 | +0.669 | -0.033 | -0.028 / -0.011 | -0.019 / +0.008 | 0.8562287542491501 | 0.56 | — |
| tsception_ding_ea | lnso10_lco | sr_val_res | base | +0.462 | +0.106 | +0.051 / +0.049 | -0.004 / -0.011 | 0.5790841831633673 | 0.56 | — |
| tsception_ding_ea | split_fm | sr_aro_bin | base | +0.176 | — | +0.016 / +0.012 | — | — | 0.85 | — |
| tsception_ding_ea | split_fm | sr_aro_bin | perm0 | +0.361 | — | +0.080 / +0.050 | — | — | 0.85 | — |
| tsception_ding_ea | split_fm | sr_val_bin | base | +0.486 | — | +0.041 / +0.027 | — | — | 0.88 | — |
| tsception_ding_ea | split_fm | sr_val_bin | perm0 | +0.461 | — | +0.025 / +0.045 | — | — | 0.88 | — |
| tsception_ding_ea | split_fm_lco | sr_aro_bin | base | +0.298 | +0.372 | +0.042 / +0.030 | +0.032 / +0.019 | 0.1339732053589282 | 0.85 | — |
| tsception_ding_ea | split_fm_lco | sr_aro_bin | perm0 | +0.658 | +0.139 | -0.024 / -0.066 | +0.076 / +0.039 | 0.03419316136772645 | 0.85 | — |
| tsception_ding_ea | split_fm_lco | sr_val_bin | base | +0.447 | -0.034 | +0.009 / +0.006 | +0.032 / +0.036 | 0.3051389722055589 | 0.88 | — |
| tsception_ding_ea | split_fm_lco | sr_val_bin | perm0 | +0.440 | -0.264 | -0.012 / -0.003 | +0.060 / +0.050 | 0.09078184363127374 | 0.88 | — |
| tsception_ding_ea | split_fm_lco | sr_val_bintr | base | +0.582 | -0.014 | +0.057 / +0.064 | -0.009 / -0.029 | 0.6056788642271546 | 0.88 | — |

### BA binaria: label provata contro label di categoria (valenza)

| config | protocollo | condizione | BA sr_val_bin | BA val2 (categoria) |
|---|---|---|---|---|
| cbramod_ft_official | lnso10_lco | seen | 0.626 | nan |
| cbramod_ft_official | lnso10_lco | unseen | 0.519 | nan |
| cbramod_ft_official | split_fm | all | 0.567 | 0.728 |
| cbramod_ft_official | split_fm | tk0 | 0.551 | 0.737 |
| cbramod_ft_official | split_fm | tk1 | 0.607 | 0.708 |
| cbramod_ft_official | split_fm | tk2 | 0.557 | 0.741 |
| cbramod_ft_official | split_fm_lco | seen | 0.554 | 0.729 |
| cbramod_ft_official | split_fm_lco | unseen | 0.508 | 0.549 |
| cbramod_scratch_ft_warmup | split_fm_lco | seen | 0.563 | nan |
| cbramod_scratch_ft_warmup | split_fm_lco | unseen | 0.514 | nan |
| const_majority | split_fm | all | nan | 0.500 |
| const_majority | split_fm_lco | seen | nan | 0.500 |
| const_majority | split_fm_lco | unseen | nan | 0.500 |
| de_asym_lr | lnso10_lco | seen | nan | 0.574 |
| de_asym_lr | lnso10_lco | unseen | nan | 0.532 |
| de_asym_lr | split_fm | all | nan | 0.543 |
| de_asym_lr | split_fm_lco | seen | nan | 0.553 |
| de_asym_lr | split_fm_lco | unseen | nan | 0.509 |
| de_asym_lr_zsub | lnso10 | all | 0.554 | nan |
| de_asym_lr_zsub | lnso10 | tk0 | 0.570 | nan |
| de_asym_lr_zsub | lnso10 | tk1 | 0.535 | nan |
| de_asym_lr_zsub | lnso10 | tk2 | 0.563 | nan |
| de_asym_lr_zsub | lnso10_lco | seen | 0.561 | 0.619 |
| de_asym_lr_zsub | lnso10_lco | unseen | 0.518 | 0.557 |
| de_asym_lr_zsub | split_fm | all | 0.539 | 0.580 |
| de_asym_lr_zsub | split_fm | tk0 | 0.536 | 0.616 |
| de_asym_lr_zsub | split_fm | tk1 | 0.538 | 0.516 |
| de_asym_lr_zsub | split_fm | tk2 | 0.570 | 0.607 |
| de_asym_lr_zsub | split_fm_lco | seen | 0.545 | 0.588 |
| de_asym_lr_zsub | split_fm_lco | unseen | 0.522 | 0.547 |
| reve_base | split_fm | all | 0.544 | 0.673 |
| reve_base | split_fm | tk0 | 0.532 | 0.690 |
| reve_base | split_fm | tk1 | 0.568 | 0.650 |
| reve_base | split_fm | tk2 | 0.542 | 0.680 |
| reve_base | split_fm_lco | seen | 0.545 | 0.702 |
| reve_base | split_fm_lco | unseen | 0.516 | 0.545 |
| tsception_ding_ea | lnso10_lco | seen | 0.547 | nan |
| tsception_ding_ea | lnso10_lco | unseen | 0.504 | nan |
| tsception_ding_ea | split_fm | all | 0.516 | nan |
| tsception_ding_ea | split_fm | tk0 | 0.508 | nan |
| tsception_ding_ea | split_fm | tk1 | 0.514 | nan |
| tsception_ding_ea | split_fm | tk2 | 0.512 | nan |
| tsception_ding_ea | split_fm_lco | seen | 0.528 | nan |
| tsception_ding_ea | split_fm_lco | unseen | 0.510 | nan |
| tsception_ea | lnso10_lco | seen | nan | 0.601 |
| tsception_ea | lnso10_lco | unseen | nan | 0.527 |
| tsception_ea | split_fm | all | nan | 0.556 |
| tsception_ea | split_fm | tk0 | nan | 0.576 |
| tsception_ea | split_fm | tk1 | nan | 0.543 |
| tsception_ea | split_fm | tk2 | nan | 0.548 |
| tsception_ea | split_fm_lco | seen | nan | 0.586 |
| tsception_ea | split_fm_lco | unseen | nan | 0.515 |
