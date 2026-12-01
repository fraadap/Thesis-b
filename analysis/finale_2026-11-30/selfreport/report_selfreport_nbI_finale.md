
## Sessione 03 — label da self-report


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
| reve_base | split_fm | sr_aro_bin | base | +0.532 | — | -0.029 / -0.009 | — | — | 0.85 | — |
| reve_base | split_fm | sr_val_bin | base | +0.626 | — | +0.051 / +0.034 | — | — | 0.88 | — |
| reve_base | split_fm_lco | sr_aro_bin | base | +0.482 | +0.099 | -0.031 / -0.016 | -0.017 / -0.013 | 0.7838432313537292 | 0.85 | — |
| reve_base | split_fm_lco | sr_aro_bin | perm0 | +0.570 | +0.221 | +0.042 / +0.052 | -0.025 / -0.036 | 0.7190561887622475 | 0.85 | — |
| reve_base | split_fm_lco | sr_val_bin | base | +0.710 | -0.008 | +0.064 / +0.043 | +0.039 / +0.022 | 0.13017396520695862 | 0.88 | — |
| reve_base | split_fm_lco | sr_val_bin | perm0 | +0.685 | -0.106 | +0.088 / +0.046 | +0.054 / +0.021 | 0.08418316336732654 | 0.88 | — |

### BA binaria: label provata contro label di categoria (valenza)

| config | protocollo | condizione | BA sr_val_bin | BA val2 (categoria) |
|---|---|---|---|---|
| cbramod_ft_official | lnso10_lco | seen | 0.626 | nan |
| cbramod_ft_official | lnso10_lco | unseen | 0.519 | nan |
| cbramod_ft_official | split_fm | all | 0.567 | nan |
| cbramod_ft_official | split_fm | tk0 | 0.551 | nan |
| cbramod_ft_official | split_fm | tk1 | 0.607 | nan |
| cbramod_ft_official | split_fm | tk2 | 0.557 | nan |
| cbramod_ft_official | split_fm_lco | seen | 0.554 | nan |
| cbramod_ft_official | split_fm_lco | unseen | 0.508 | nan |
| cbramod_scratch_ft_warmup | split_fm_lco | seen | 0.563 | nan |
| cbramod_scratch_ft_warmup | split_fm_lco | unseen | 0.514 | nan |
| reve_base | split_fm | all | 0.544 | nan |
| reve_base | split_fm | tk0 | 0.532 | nan |
| reve_base | split_fm | tk1 | 0.568 | nan |
| reve_base | split_fm | tk2 | 0.542 | nan |
| reve_base | split_fm_lco | seen | 0.545 | nan |
| reve_base | split_fm_lco | unseen | 0.516 | nan |
