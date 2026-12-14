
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

### Rianalisi delle predizioni a 9 classi (H2), variante base

| config | protocollo | item | condizione | residui | entro clip | tra clip | p residui | memorizzatore entro clip |
|---|---|---|---|---|---|---|---|---|
| cbramod_ft_official | lnso10_lco | valence | seen | +0.073 | +0.042 | +0.899 | 0.0004 | -0.267 |
| cbramod_ft_official | lnso10_lco | valence | unseen | +0.032 | +0.037 | +0.119 | 0.035 | -0.160 |
| cbramod_ft_official | split_fm | valence | all | +0.088 | +0.089 | +0.779 | 0.0144 | +0.000 |
| cbramod_ft_official | split_fm_lco | valence | seen | +0.079 | +0.082 | +0.781 | 0.0264 | +0.000 |
| cbramod_ft_official | split_fm_lco | valence | unseen | +0.026 | +0.032 | +0.084 | 0.247 | +0.000 |
| cbramod_ft_official | split_fm_within | valence | all | +0.063 | +0.086 | +0.772 | 0.0684 | +0.000 |
| cbramod_ft_official_w4 | split_fm_lco | valence | seen | +0.092 | +0.064 | +0.732 | 0.0132 | +0.000 |
| cbramod_ft_official_w4 | split_fm_lco | valence | unseen | +0.027 | +0.008 | -0.175 | 0.255 | +0.000 |
| cbramod_ft_official_warmup | split_fm | valence | all | +0.061 | +0.078 | +0.766 | 0.0646 | +0.000 |
| cbramod_ft_official_warmup | split_fm_lco | valence | seen | +0.064 | +0.094 | +0.776 | 0.054 | +0.000 |
| cbramod_ft_official_warmup | split_fm_lco | valence | unseen | +0.006 | +0.010 | +0.053 | 0.433 | +0.000 |
| cbramod_lora_r2 | lnso10 | valence | all | +0.081 | +0.059 | +0.872 | 0.0002 | -0.234 |
| cbramod_lora_r2 | lnso10_lco | valence | seen | +0.084 | +0.066 | +0.895 | 0.0002 | -0.267 |
| cbramod_lora_r2 | lnso10_lco | valence | unseen | +0.011 | +0.015 | +0.208 | 0.259 | -0.160 |
| cbramod_lora_r2 | split_fm | valence | all | +0.080 | +0.075 | +0.788 | 0.022 | +0.000 |
| cbramod_lora_r2 | split_fm_lco | valence | seen | +0.102 | +0.086 | +0.800 | 0.0058 | +0.000 |
| cbramod_lora_r2 | split_fm_lco | valence | unseen | +0.011 | +0.021 | +0.092 | 0.379 | +0.000 |
| cbramod_lora_r2_ea | split_fm | valence | all | +0.044 | +0.044 | +0.706 | 0.129 | +0.000 |
| cbramod_lora_r2_ea | split_fm_lco | valence | seen | +0.043 | +0.052 | +0.722 | 0.142 | +0.000 |
| cbramod_lora_r2_ea | split_fm_lco | valence | unseen | +0.022 | +0.021 | +0.086 | 0.282 | +0.000 |
| cbramod_lora_r2_zsub | split_fm | valence | all | +0.091 | +0.091 | +0.755 | 0.0084 | +0.000 |
| cbramod_scratch_ft | split_fm | valence | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_scratch_ft_definit | split_fm | valence | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_scratch_ft_definit_warmup | split_fm | valence | all | +0.106 | +0.120 | +0.751 | 0.0066 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm | valence | all | +0.043 | +0.034 | +0.747 | 0.143 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm_lco | valence | seen | +0.062 | +0.041 | +0.781 | 0.0612 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm_lco | valence | unseen | +0.054 | +0.050 | +0.003 | 0.0596 | +0.000 |
| cbramod_twophase_pre | split_fm | valence | all | +0.047 | +0.049 | +0.717 | 0.119 | +0.000 |
| cbramod_twophase_pre | split_fm_lco | valence | seen | +0.049 | +0.054 | +0.779 | 0.11 | +0.000 |
| cbramod_twophase_pre | split_fm_lco | valence | unseen | -0.012 | -0.007 | +0.081 | 0.611 | +0.000 |
| cbramod_twophase_scratch | split_fm | valence | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_twophase_scratch | split_fm_lco | valence | seen | -0.031 | -0.006 | -0.017 | 0.967 | +0.000 |
| cbramod_twophase_scratch | split_fm_lco | valence | unseen | -0.003 | -0.013 | -0.001 | 0.945 | +0.000 |
| eegnet_cbramod_recipe | split_fm | valence | all | +0.106 | +0.076 | +0.583 | 0.0034 | +0.000 |
| eegnet_cbramod_recipe | split_fm_lco | valence | seen | +0.077 | +0.047 | +0.338 | 0.0238 | +0.000 |
| eegnet_cbramod_recipe | split_fm_lco | valence | unseen | +0.085 | +0.065 | -0.069 | 0.0114 | +0.000 |
| eegnet_ea | split_fm | valence | all | +0.059 | +0.048 | +0.707 | 0.0462 | +0.000 |
| eegnet_ea | split_fm_lco | valence | seen | +0.071 | +0.044 | +0.745 | 0.018 | +0.000 |
| eegnet_ea | split_fm_lco | valence | unseen | +0.002 | -0.013 | +0.332 | 0.474 | +0.000 |
| eegnet_lawhern | split_fm | valence | all | +0.095 | +0.067 | +0.531 | 0.0062 | +0.000 |
| eegnet_lawhern | split_fm_lco | valence | seen | +0.056 | +0.038 | +0.257 | 0.073 | +0.000 |
| eegnet_lawhern | split_fm_lco | valence | unseen | +0.097 | +0.095 | -0.033 | 0.0048 | +0.000 |
| eegnet_lawhern_ea | split_fm | valence | all | +0.019 | +0.027 | +0.732 | 0.3 | +0.000 |
| eegnet_lawhern_ea | split_fm_lco | valence | seen | +0.056 | +0.056 | +0.714 | 0.071 | +0.000 |
| eegnet_lawhern_ea | split_fm_lco | valence | unseen | -0.000 | -0.008 | -0.016 | 0.497 | +0.000 |
| eegnet_lawhern_ea | split_fm_within | valence | all | -0.000 | +0.006 | +0.752 | 0.497 | +0.000 |
| eegnet_lawhern_ea_long | split_fm | valence | all | +0.029 | +0.035 | +0.722 | 0.201 | +0.000 |
| eegnet_lawhern_ea_w4 | split_fm | valence | all | +0.012 | +0.010 | +0.708 | 0.366 | +0.000 |
| eegnet_noalign | split_fm | valence | all | +0.023 | +0.005 | +0.271 | 0.298 | +0.000 |
| reve_base | lnso10_lco | valence | seen | +0.031 | +0.010 | +0.873 | 0.0346 | -0.267 |
| reve_base | lnso10_lco | valence | unseen | +0.021 | +0.017 | +0.126 | 0.108 | -0.160 |
| reve_base | split_fm | valence | all | +0.033 | +0.017 | +0.718 | 0.185 | +0.000 |
| reve_base | split_fm_lco | valence | seen | +0.024 | +0.030 | +0.734 | 0.255 | +0.000 |
| reve_base | split_fm_lco | valence | unseen | +0.009 | -0.004 | +0.102 | 0.395 | +0.000 |
| reve_base_ea | split_fm | valence | all | +0.012 | -0.005 | +0.681 | 0.351 | +0.000 |
| reve_base_gradscaler | split_fm | valence | all | +0.020 | +0.010 | +0.705 | 0.284 | +0.000 |
| reve_base_lora16 | split_fm | valence | all | +0.058 | +0.045 | +0.778 | 0.0618 | +0.000 |
| reve_base_lora16 | split_fm_lco | valence | seen | +0.060 | +0.088 | +0.743 | 0.061 | +0.000 |
| reve_base_lora16 | split_fm_lco | valence | unseen | +0.006 | -0.007 | +0.069 | 0.406 | +0.000 |
| reve_base_lp | split_fm | valence | all | +0.059 | +0.084 | +0.763 | 0.0764 | +0.000 |
| reve_base_scratch | split_fm | valence | all | +0.092 | +0.053 | +0.250 | 0.0048 | +0.000 |
| reve_base_scratch | split_fm_lco | valence | seen | +0.060 | +0.032 | +0.084 | 0.0162 | +0.000 |
| reve_base_scratch | split_fm_lco | valence | unseen | +0.076 | +0.074 | -0.114 | 0.0036 | +0.000 |
| reve_base_yamldropout | split_fm | valence | all | +0.035 | +0.020 | +0.731 | 0.172 | +0.000 |
| reve_base_zsub | split_fm | valence | all | +0.035 | +0.017 | +0.683 | 0.168 | +0.000 |
| tsception_ding | split_fm | valence | all | -0.020 | -0.007 | +0.258 | 0.91 | +0.000 |
| tsception_ding_ea | split_fm | valence | all | +0.067 | +0.044 | +0.583 | 0.0358 | +0.000 |
| tsception_ding_ea | split_fm_lco | valence | seen | +0.046 | +0.018 | +0.690 | 0.108 | +0.000 |
| tsception_ding_ea | split_fm_lco | valence | unseen | -0.021 | -0.016 | +0.060 | 0.728 | +0.000 |
| tsception_ding_ea | split_fm_within | valence | all | +0.013 | -0.035 | +0.766 | 0.379 | +0.000 |
| tsception_ding_ea_w2 | split_fm_lco | valence | seen | +0.030 | +0.005 | +0.614 | 0.228 | +0.000 |
| tsception_ding_ea_w2 | split_fm_lco | valence | unseen | +0.037 | +0.001 | +0.022 | 0.197 | +0.000 |
| tsception_ding_ea_w4 | split_fm_lco | valence | seen | +0.071 | +0.031 | +0.695 | 0.0374 | +0.000 |
| tsception_ding_ea_w4 | split_fm_lco | valence | unseen | +0.044 | +0.023 | +0.049 | 0.146 | +0.000 |
| tsception_ea | lnso10 | valence | all | +0.012 | +0.025 | +0.670 | 0.185 | -0.234 |
| tsception_ea | lnso10_lco | valence | seen | +0.018 | +0.020 | +0.674 | 0.118 | -0.267 |
| tsception_ea | lnso10_lco | valence | unseen | -0.009 | -0.002 | +0.274 | 0.714 | -0.160 |
| tsception_ea | split_fm | valence | all | +0.058 | +0.040 | +0.651 | 0.0348 | +0.000 |
| tsception_ea | split_fm_lco | valence | seen | +0.043 | +0.014 | +0.741 | 0.119 | +0.000 |
| tsception_ea | split_fm_lco | valence | unseen | -0.024 | -0.048 | +0.159 | 0.748 | +0.000 |
| tsception_noalign | split_fm | valence | all | -0.004 | -0.019 | +0.193 | 0.504 | +0.000 |
| cbramod_ft_official | lnso10_lco | arousal | seen | -0.015 | -0.038 | +0.951 | 0.816 | -0.198 |
| cbramod_ft_official | lnso10_lco | arousal | unseen | -0.028 | -0.025 | +0.118 | 0.947 | -0.088 |
| cbramod_ft_official | split_fm | arousal | all | +0.025 | +0.005 | +0.776 | 0.268 | +0.000 |
| cbramod_ft_official | split_fm_lco | arousal | seen | +0.033 | -0.016 | +0.795 | 0.217 | +0.000 |
| cbramod_ft_official | split_fm_lco | arousal | unseen | -0.000 | +0.019 | -0.089 | 0.501 | +0.000 |
| cbramod_ft_official | split_fm_within | arousal | all | +0.044 | +0.027 | +0.782 | 0.143 | +0.000 |
| cbramod_ft_official_w4 | split_fm_lco | arousal | seen | +0.036 | +0.008 | +0.784 | 0.207 | +0.000 |
| cbramod_ft_official_w4 | split_fm_lco | arousal | unseen | -0.009 | -0.005 | -0.227 | 0.584 | +0.000 |
| cbramod_ft_official_warmup | split_fm | arousal | all | +0.019 | +0.023 | +0.776 | 0.319 | +0.000 |
| cbramod_ft_official_warmup | split_fm_lco | arousal | seen | +0.025 | -0.002 | +0.803 | 0.276 | +0.000 |
| cbramod_ft_official_warmup | split_fm_lco | arousal | unseen | +0.042 | +0.066 | +0.116 | 0.143 | +0.000 |
| cbramod_lora_r2 | lnso10 | arousal | all | -0.020 | -0.033 | +0.912 | 0.889 | -0.168 |
| cbramod_lora_r2 | lnso10_lco | arousal | seen | -0.004 | -0.028 | +0.934 | 0.579 | -0.198 |
| cbramod_lora_r2 | lnso10_lco | arousal | unseen | -0.016 | -0.022 | +0.209 | 0.822 | -0.088 |
| cbramod_lora_r2 | split_fm | arousal | all | +0.003 | -0.007 | +0.795 | 0.473 | +0.000 |
| cbramod_lora_r2 | split_fm_lco | arousal | seen | +0.023 | +0.012 | +0.790 | 0.288 | +0.000 |
| cbramod_lora_r2 | split_fm_lco | arousal | unseen | -0.027 | -0.021 | -0.004 | 0.768 | +0.000 |
| cbramod_lora_r2_ea | split_fm | arousal | all | +0.007 | +0.002 | +0.650 | 0.435 | +0.000 |
| cbramod_lora_r2_ea | split_fm_lco | arousal | seen | +0.017 | -0.014 | +0.694 | 0.335 | +0.000 |
| cbramod_lora_r2_ea | split_fm_lco | arousal | unseen | +0.036 | +0.034 | -0.106 | 0.185 | +0.000 |
| cbramod_lora_r2_zsub | split_fm | arousal | all | +0.064 | +0.040 | +0.786 | 0.0492 | +0.000 |
| cbramod_scratch_ft | split_fm | arousal | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_scratch_ft_definit | split_fm | arousal | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_scratch_ft_definit_warmup | split_fm | arousal | all | +0.007 | +0.002 | +0.774 | 0.429 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm | arousal | all | +0.030 | +0.006 | +0.774 | 0.213 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm_lco | arousal | seen | +0.062 | +0.012 | +0.806 | 0.0628 | +0.000 |
| cbramod_scratch_ft_warmup | split_fm_lco | arousal | unseen | -0.033 | -0.018 | +0.045 | 0.825 | +0.000 |
| cbramod_twophase_pre | split_fm | arousal | all | +0.020 | -0.013 | +0.829 | 0.313 | +0.000 |
| cbramod_twophase_pre | split_fm_lco | arousal | seen | +0.026 | +0.001 | +0.802 | 0.272 | +0.000 |
| cbramod_twophase_pre | split_fm_lco | arousal | unseen | +0.015 | +0.021 | +0.146 | 0.359 | +0.000 |
| cbramod_twophase_scratch | split_fm | arousal | all | +0.000 | +0.000 | +0.000 | 1 | +0.000 |
| cbramod_twophase_scratch | split_fm_lco | arousal | seen | +0.002 | -0.002 | +0.161 | 0.34 | +0.000 |
| cbramod_twophase_scratch | split_fm_lco | arousal | unseen | +0.019 | +0.024 | -0.187 | 0.134 | +0.000 |
| eegnet_cbramod_recipe | split_fm | arousal | all | +0.012 | -0.006 | +0.612 | 0.402 | +0.000 |
| eegnet_cbramod_recipe | split_fm_lco | arousal | seen | +0.016 | -0.014 | +0.545 | 0.347 | +0.000 |
| eegnet_cbramod_recipe | split_fm_lco | arousal | unseen | +0.013 | +0.039 | -0.125 | 0.355 | +0.000 |
| eegnet_ea | split_fm | arousal | all | +0.018 | +0.038 | +0.448 | 0.306 | +0.000 |
| eegnet_ea | split_fm_lco | arousal | seen | -0.008 | -0.008 | +0.640 | 0.593 | +0.000 |
| eegnet_ea | split_fm_lco | arousal | unseen | +0.054 | +0.057 | +0.159 | 0.0472 | +0.000 |
| eegnet_lawhern | split_fm | arousal | all | -0.009 | -0.008 | +0.611 | 0.595 | +0.000 |
| eegnet_lawhern | split_fm_lco | arousal | seen | +0.063 | +0.039 | +0.523 | 0.057 | +0.000 |
| eegnet_lawhern | split_fm_lco | arousal | unseen | +0.017 | +0.044 | -0.127 | 0.288 | +0.000 |
| eegnet_lawhern_ea | split_fm | arousal | all | +0.052 | +0.033 | +0.768 | 0.0778 | +0.000 |
| eegnet_lawhern_ea | split_fm_lco | arousal | seen | +0.068 | +0.030 | +0.799 | 0.0342 | +0.000 |
| eegnet_lawhern_ea | split_fm_lco | arousal | unseen | -0.020 | -0.038 | -0.133 | 0.738 | +0.000 |
| eegnet_lawhern_ea | split_fm_within | arousal | all | +0.024 | +0.029 | +0.691 | 0.295 | +0.000 |
| eegnet_lawhern_ea_long | split_fm | arousal | all | +0.039 | +0.032 | +0.735 | 0.145 | +0.000 |
| eegnet_lawhern_ea_w4 | split_fm | arousal | all | -0.003 | +0.006 | +0.431 | 0.527 | +0.000 |
| eegnet_noalign | split_fm | arousal | all | +0.008 | +0.018 | +0.206 | 0.442 | +0.000 |
| reve_base | lnso10_lco | arousal | seen | -0.020 | -0.040 | +0.937 | 0.876 | -0.198 |
| reve_base | lnso10_lco | arousal | unseen | -0.006 | +0.002 | +0.240 | 0.638 | -0.088 |
| reve_base | split_fm | arousal | all | +0.001 | +0.008 | +0.711 | 0.479 | +0.000 |
| reve_base | split_fm_lco | arousal | seen | -0.006 | -0.025 | +0.689 | 0.537 | +0.000 |
| reve_base | split_fm_lco | arousal | unseen | -0.032 | -0.023 | +0.167 | 0.831 | +0.000 |
| reve_base_ea | split_fm | arousal | all | -0.008 | -0.014 | +0.598 | 0.545 | +0.000 |
| reve_base_gradscaler | split_fm | arousal | all | +0.011 | +0.026 | +0.724 | 0.396 | +0.000 |
| reve_base_lora16 | split_fm | arousal | all | -0.012 | -0.009 | +0.701 | 0.625 | +0.000 |
| reve_base_lora16 | split_fm_lco | arousal | seen | -0.024 | -0.058 | +0.718 | 0.728 | +0.000 |
| reve_base_lora16 | split_fm_lco | arousal | unseen | -0.011 | +0.002 | +0.118 | 0.628 | +0.000 |
| reve_base_lp | split_fm | arousal | all | -0.011 | -0.024 | +0.589 | 0.613 | +0.000 |
| reve_base_scratch | split_fm | arousal | all | +0.006 | +0.029 | +0.253 | 0.438 | +0.000 |
| reve_base_scratch | split_fm_lco | arousal | seen | +0.016 | +0.050 | +0.005 | 0.332 | +0.000 |
| reve_base_scratch | split_fm_lco | arousal | unseen | +0.008 | +0.039 | +0.055 | 0.438 | +0.000 |
| reve_base_yamldropout | split_fm | arousal | all | +0.009 | +0.015 | +0.700 | 0.406 | +0.000 |
| reve_base_zsub | split_fm | arousal | all | +0.007 | -0.005 | +0.713 | 0.42 | +0.000 |
| tsception_ding | split_fm | arousal | all | -0.019 | -0.020 | +0.295 | 0.529 | +0.000 |
| tsception_ding_ea | split_fm | arousal | all | +0.016 | +0.007 | +0.501 | 0.316 | +0.000 |
| tsception_ding_ea | split_fm_lco | arousal | seen | -0.018 | -0.014 | +0.504 | 0.675 | +0.000 |
| tsception_ding_ea | split_fm_lco | arousal | unseen | +0.106 | +0.113 | +0.264 | 0.0022 | +0.000 |
| tsception_ding_ea | split_fm_within | arousal | all | +0.113 | +0.085 | +0.545 | 0.004 | +0.000 |
| tsception_ding_ea_w2 | split_fm_lco | arousal | seen | +0.055 | +0.058 | +0.459 | 0.098 | +0.000 |
| tsception_ding_ea_w2 | split_fm_lco | arousal | unseen | -0.000 | +0.027 | -0.002 | 0.508 | +0.000 |
| tsception_ding_ea_w4 | split_fm_lco | arousal | seen | -0.001 | -0.022 | +0.455 | 0.518 | +0.000 |
| tsception_ding_ea_w4 | split_fm_lco | arousal | unseen | +0.085 | +0.083 | +0.080 | 0.022 | +0.000 |
| tsception_ea | lnso10 | arousal | all | +0.019 | +0.018 | +0.706 | 0.101 | -0.168 |
| tsception_ea | lnso10_lco | arousal | seen | -0.000 | -0.002 | +0.795 | 0.504 | -0.198 |
| tsception_ea | lnso10_lco | arousal | unseen | +0.036 | +0.037 | +0.389 | 0.0078 | -0.088 |
| tsception_ea | split_fm | arousal | all | +0.038 | +0.034 | +0.452 | 0.146 | +0.000 |
| tsception_ea | split_fm_lco | arousal | seen | +0.005 | -0.009 | +0.564 | 0.437 | +0.000 |
| tsception_ea | split_fm_lco | arousal | unseen | +0.068 | +0.059 | +0.396 | 0.0278 | +0.000 |
| tsception_noalign | split_fm | arousal | all | -0.001 | -0.009 | +0.202 | 0.41 | +0.000 |

**Trial concordanti contro discordanti (accuratezza a 9 classi per soggetto)**

- cbramod_ft_official lnso10_lco seen: concordanti 0.879, discordanti 0.890, p 0.154
- cbramod_ft_official lnso10_lco unseen: concordanti 0.102, discordanti 0.081, p 0.134
- cbramod_ft_official split_fm all: concordanti 0.778, discordanti 0.750, p 0.689
- cbramod_ft_official split_fm_lco seen: concordanti 0.793, discordanti 0.771, p 0.57
- cbramod_ft_official split_fm_lco unseen: concordanti 0.121, discordanti 0.085, p 0.37
- cbramod_ft_official split_fm_within all: concordanti 0.627, discordanti 0.559, p 0.151
- cbramod_ft_official_w4 split_fm_lco seen: concordanti 0.642, discordanti 0.645, p 0.891
- cbramod_ft_official_w4 split_fm_lco unseen: concordanti 0.076, discordanti 0.102, p 0.492
- cbramod_ft_official_warmup split_fm all: concordanti 0.760, discordanti 0.691, p 0.14
- cbramod_ft_official_warmup split_fm_lco seen: concordanti 0.767, discordanti 0.723, p 0.211
- cbramod_ft_official_warmup split_fm_lco unseen: concordanti 0.153, discordanti 0.095, p 0.398
- cbramod_lora_r2 lnso10 all: concordanti 0.847, discordanti 0.869, p 0.0643
- cbramod_lora_r2 lnso10_lco seen: concordanti 0.864, discordanti 0.874, p 0.164
- cbramod_lora_r2 lnso10_lco unseen: concordanti 0.111, discordanti 0.115, p 0.703
- cbramod_lora_r2 split_fm all: concordanti 0.774, discordanti 0.742, p 0.758
- cbramod_lora_r2 split_fm_lco seen: concordanti 0.809, discordanti 0.750, p 0.27
- cbramod_lora_r2 split_fm_lco unseen: concordanti 0.190, discordanti 0.101, p 0.287
- cbramod_lora_r2_ea split_fm all: concordanti 0.580, discordanti 0.575, p 0.893
- cbramod_lora_r2_ea split_fm_lco seen: concordanti 0.682, discordanti 0.628, p 0.164
- cbramod_lora_r2_ea split_fm_lco unseen: concordanti 0.174, discordanti 0.107, p 0.098
- cbramod_lora_r2_zsub split_fm all: concordanti 0.767, discordanti 0.706, p 0.173
- cbramod_scratch_ft split_fm all: concordanti 0.000, discordanti 0.000, p 1
- cbramod_scratch_ft_definit split_fm all: concordanti 0.000, discordanti 0.000, p 1
- cbramod_scratch_ft_definit_warmup split_fm all: concordanti 0.762, discordanti 0.691, p 0.251
- cbramod_scratch_ft_warmup split_fm all: concordanti 0.775, discordanti 0.793, p 0.661
- cbramod_scratch_ft_warmup split_fm_lco seen: concordanti 0.805, discordanti 0.767, p 0.338
- cbramod_scratch_ft_warmup split_fm_lco unseen: concordanti 0.087, discordanti 0.117, p 0.266
- cbramod_twophase_pre split_fm all: concordanti 0.728, discordanti 0.715, p 0.91
- cbramod_twophase_pre split_fm_lco seen: concordanti 0.738, discordanti 0.706, p 0.33
- cbramod_twophase_pre split_fm_lco unseen: concordanti 0.158, discordanti 0.073, p 0.0987
- cbramod_twophase_scratch split_fm all: concordanti 0.000, discordanti 0.000, p 1
- cbramod_twophase_scratch split_fm_lco seen: concordanti 0.046, discordanti 0.038, p 0.526
- cbramod_twophase_scratch split_fm_lco unseen: concordanti 0.029, discordanti 0.051, p 0.447
- eegnet_cbramod_recipe split_fm all: concordanti 0.234, discordanti 0.266, p 0.525
- eegnet_cbramod_recipe split_fm_lco seen: concordanti 0.117, discordanti 0.187, p 0.0285
- eegnet_cbramod_recipe split_fm_lco unseen: concordanti 0.074, discordanti 0.095, p 0.543
- eegnet_ea split_fm all: concordanti 0.313, discordanti 0.283, p 0.456
- eegnet_ea split_fm_lco seen: concordanti 0.344, discordanti 0.353, p 0.961
- eegnet_ea split_fm_lco unseen: concordanti 0.141, discordanti 0.090, p 0.0654
- eegnet_lawhern split_fm all: concordanti 0.375, discordanti 0.359, p 0.91
- eegnet_lawhern split_fm_lco seen: concordanti 0.283, discordanti 0.295, p 0.939
- eegnet_lawhern split_fm_lco unseen: concordanti 0.112, discordanti 0.136, p 0.951
- eegnet_lawhern_ea split_fm all: concordanti 0.667, discordanti 0.640, p 0.903
- eegnet_lawhern_ea split_fm_lco seen: concordanti 0.763, discordanti 0.731, p 0.52
- eegnet_lawhern_ea split_fm_lco unseen: concordanti 0.078, discordanti 0.074, p 0.744
- eegnet_lawhern_ea split_fm_within all: concordanti 0.467, discordanti 0.464, p 0.876
- eegnet_lawhern_ea_long split_fm all: concordanti 0.667, discordanti 0.640, p 0.903
- eegnet_lawhern_ea_w4 split_fm all: concordanti 0.298, discordanti 0.274, p 0.843
- eegnet_noalign split_fm all: concordanti 0.142, discordanti 0.204, p 0.119
- reve_base lnso10_lco seen: concordanti 0.719, discordanti 0.744, p 0.0205
- reve_base lnso10_lco unseen: concordanti 0.122, discordanti 0.132, p 0.956
- reve_base split_fm all: concordanti 0.685, discordanti 0.581, p 0.0459
- reve_base split_fm_lco seen: concordanti 0.626, discordanti 0.588, p 0.375
- reve_base split_fm_lco unseen: concordanti 0.171, discordanti 0.135, p 0.958
- reve_base_ea split_fm all: concordanti 0.424, discordanti 0.445, p 0.548
- reve_base_gradscaler split_fm all: concordanti 0.669, discordanti 0.628, p 0.411
- reve_base_lora16 split_fm all: concordanti 0.583, discordanti 0.515, p 0.23
- reve_base_lora16 split_fm_lco seen: concordanti 0.618, discordanti 0.566, p 0.592
- reve_base_lora16 split_fm_lco unseen: concordanti 0.168, discordanti 0.127, p 0.723
- reve_base_lp split_fm all: concordanti 0.434, discordanti 0.439, p 0.808
- reve_base_scratch split_fm all: concordanti 0.110, discordanti 0.108, p 0.843
- reve_base_scratch split_fm_lco seen: concordanti 0.134, discordanti 0.179, p 0.0726
- reve_base_scratch split_fm_lco unseen: concordanti 0.104, discordanti 0.132, p 0.313
- reve_base_yamldropout split_fm all: concordanti 0.586, discordanti 0.503, p 0.0619
- reve_base_zsub split_fm all: concordanti 0.582, discordanti 0.612, p 0.527
- tsception_ding split_fm all: concordanti 0.138, discordanti 0.134, p 0.927
- tsception_ding_ea split_fm all: concordanti 0.190, discordanti 0.206, p 0.543
- tsception_ding_ea split_fm_lco seen: concordanti 0.273, discordanti 0.249, p 0.964
- tsception_ding_ea split_fm_lco unseen: concordanti 0.116, discordanti 0.145, p 0.408
- tsception_ding_ea split_fm_within all: concordanti 0.264, discordanti 0.268, p 0.823
- tsception_ding_ea_w2 split_fm_lco seen: concordanti 0.175, discordanti 0.233, p 0.0597
- tsception_ding_ea_w2 split_fm_lco unseen: concordanti 0.094, discordanti 0.137, p 0.327
- tsception_ding_ea_w4 split_fm_lco seen: concordanti 0.196, discordanti 0.230, p 0.338
- tsception_ding_ea_w4 split_fm_lco unseen: concordanti 0.129, discordanti 0.128, p 0.835
- tsception_ea lnso10 all: concordanti 0.280, discordanti 0.263, p 0.0962
- tsception_ea lnso10_lco seen: concordanti 0.341, discordanti 0.351, p 0.608
- tsception_ea lnso10_lco unseen: concordanti 0.132, discordanti 0.148, p 0.686
- tsception_ea split_fm all: concordanti 0.203, discordanti 0.235, p 0.417
- tsception_ea split_fm_lco seen: concordanti 0.309, discordanti 0.302, p 0.726
- tsception_ea split_fm_lco unseen: concordanti 0.126, discordanti 0.150, p 0.369
- tsception_noalign split_fm all: concordanti 0.140, discordanti 0.113, p 0.465
