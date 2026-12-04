# R3 analysis (auto-generated)

Runs: {'baseline': 60, 'latent': 60}, seeds 100–105

## Verdict (H3, perfect vs near-perfect baseline)

**partial** — A1 holds, A2 fails, KA not triggered, KB not triggered

```
{
 "primary": {
  "n_P": 36,
  "n_N": 18,
  "n_B": 6,
  "A1_detail": {
   "n": 36,
   "hits": 35,
   "frac": 0.9722222222222222,
   "wilson95": [
    0.8582996626496918,
    0.9950797197044302
   ]
  },
  "P_used": {
   "n": 36,
   "hits": 1,
   "frac": 0.027777777777777776,
   "wilson95": [
    0.004920280295569679,
    0.141700337350308
   ]
  },
  "N_used": {
   "n": 18,
   "hits": 3,
   "frac": 0.16666666666666666,
   "wilson95": [
    0.05836470400465757,
    0.39222499638359243
   ]
  },
  "fisher_one_sided_p": 0.10256410256410257,
  "A1": "holds",
  "A2": "fails",
  "KA": "not triggered",
  "KB": "not triggered",
  "verdict": "partial"
 },
 "cluster_bootstrap_descriptive": {
  "difference": 0.1388888888888889,
  "ci95": [
   -0.027777777777777776,
   0.3055555555555555
  ],
  "n_cells_P": 6,
  "n_cells_N": 3
 },
 "secondary": {
  "U1": {
   "status": "holds",
   "K1": "not triggered",
   "Q1_detail": {
    "n": 54,
    "hits": 50,
    "frac": 0.9259259259259259,
    "wilson95": [
     0.8244564280657937,
     0.9708189446763159
    ]
   },
   "K1_detail": {
    "n": 54,
    "hits": 4,
    "frac": 0.07407407407407407,
    "wilson95": [
     0.029181055323684174,
     0.17554357193420633
    ]
   }
  },
  "U2": {
   "status": "holds",
   "pearson_r": 0.7996760928734669,
   "n_cells": 10,
   "cells": [
    {
     "L": 2,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.0,
     "n_conv_prior": 9
    },
    {
     "L": 3,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.0,
     "n_conv_prior": 9
    },
    {
     "L": 3,
     "kstar": 2,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.2222,
     "n_conv_prior": 9
    },
    {
     "L": 4,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.0,
     "n_conv_prior": 9
    },
    {
     "L": 4,
     "kstar": 2,
     "share_used": 0.1667,
     "n_conv": 6,
     "share_used_prior": 0.1111,
     "n_conv_prior": 9
    },
    {
     "L": 4,
     "kstar": 3,
     "share_used": 0.1667,
     "n_conv": 6,
     "share_used_prior": 0.25,
     "n_conv_prior": 8
    },
    {
     "L": 6,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.0,
     "n_conv_prior": 9
    },
    {
     "L": 6,
     "kstar": 2,
     "share_used": 0.0,
     "n_conv": 6,
     "share_used_prior": 0.0,
     "n_conv_prior": 9
    },
    {
     "L": 6,
     "kstar": 3,
     "share_used": 0.3333,
     "n_conv": 6,
     "share_used_prior": 0.4444,
     "n_conv_prior": 9
    },
    {
     "L": 6,
     "kstar": 4,
     "share_used": 0.6667,
     "n_conv": 6,
     "share_used_prior": 0.375,
     "n_conv_prior": 8
    }
   ]
  },
  "U3": {
   "status": "fails",
   "spearman_rho": 0.2406394213070189,
   "p_one_sided": 0.12867056080627692,
   "n_runs": 24,
   "mixed_cells": [
    "L4k2",
    "L4k3",
    "L6k3",
    "L6k4"
   ]
  }
 }
}
```

## Robustness and sensitivity

```
{
 "robustness_pooled_baselines": {
  "n_P": 30,
  "n_N": 24,
  "n_B": 6,
  "A1_detail": {
   "n": 30,
   "hits": 29,
   "frac": 0.9666666666666667,
   "wilson95": [
    0.8332924860304112,
    0.9940915620051425
   ]
  },
  "P_used": {
   "n": 30,
   "hits": 1,
   "frac": 0.03333333333333333,
   "wilson95": [
    0.0059084379948573795,
    0.16670751396958874
   ]
  },
  "N_used": {
   "n": 24,
   "hits": 3,
   "frac": 0.125,
   "wilson95": [
    0.04344255039315584,
    0.3100428814785757
   ]
  },
  "fisher_one_sided_p": 0.22559928664257192,
  "A1": "holds",
  "A2": "fails",
  "KA": "not triggered",
  "KB": "not triggered",
  "verdict": "partial"
 },
 "sensitivity_zone_thresholds": {
  "P>=0.998,N>=0.99": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 42,
   "n_N": 12,
   "n_B": 6
  },
  "P>=0.9995,N>=0.99": {
   "verdict": "partial",
   "A1": "holds",
   "A2": "fails",
   "KA": "not triggered",
   "KB": "not triggered",
   "n_P": 36,
   "n_N": 18,
   "n_B": 6,
   "A1_frac": 0.9722222222222222,
   "P_used_frac": 0.027777777777777776,
   "N_used_frac": 0.16666666666666666,
   "fisher_p": 0.10256410256410257
  },
  "P>=0.999,N>=0.985": {
   "verdict": "partial",
   "A1": "holds",
   "A2": "fails",
   "KA": "not triggered",
   "KB": "not triggered",
   "n_P": 36,
   "n_N": 18,
   "n_B": 6,
   "A1_frac": 0.9722222222222222,
   "P_used_frac": 0.027777777777777776,
   "N_used_frac": 0.16666666666666666,
   "fisher_p": 0.10256410256410257
  },
  "P>=0.999,N>=0.995": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 36,
   "n_N": 12,
   "n_B": 12
  }
 }
}
```

## Cells

| cell | base_mean | base_sd | base_min | zone | n_conv | used | share_used | bypassed |
|---|---|---|---|---|---|---|---|---|
| L2k1 | 0.9986 | 0.0034 | 0.9918 | N | 6 | 0 | 0.000 | 6 |
| L3k1 | 1.0000 | 0.0000 | 1.0000 | P | 6 | 0 | 0.000 | 6 |
| L3k2 | 0.9999 | 0.0002 | 0.9995 | P | 6 | 0 | 0.000 | 6 |
| L4k1 | 1.0000 | 0.0000 | 1.0000 | P | 6 | 0 | 0.000 | 6 |
| L4k2 | 0.9999 | 0.0001 | 0.9998 | P | 6 | 1 | 0.167 | 5 |
| L4k3 | 0.9968 | 0.0042 | 0.9890 | N | 6 | 1 | 0.167 | 5 |
| L6k1 | 1.0000 | 0.0000 | 1.0000 | P | 6 | 0 | 0.000 | 6 |
| L6k2 | 1.0000 | 0.0000 | 1.0000 | P | 6 | 0 | 0.000 | 6 |
| L6k3 | 0.9907 | 0.0074 | 0.9770 | N | 6 | 2 | 0.333 | 4 |
| L6k4 | 0.9747 | 0.0266 | 0.9297 | B | 6 | 4 | 0.667 | 1 |

## Descriptive

```
{
 "isr_any_by_seed": {
  "100": 0.183,
  "101": 0.029500000000000005,
  "102": 0.0742,
  "103": 0.2,
  "104": 0.16995,
  "105": 0.17429999999999998
 },
 "latent_converged_by_L": {
  "2": "6/6",
  "3": "12/12",
  "4": "18/18",
  "6": "24/24"
 },
 "non_converged_latent": [],
 "identity_patch_maxdiff_max": 0.0,
 "zone_P_users": [
  {
   "name": "L4_k2_latent_s100",
   "base_mean": 0.9999166666666667,
   "acc": 0.998,
   "isr_max": 0.837,
   "isr_first": 0.837
  }
 ],
 "zone_P_between_thresholds": []
}
```


## All latent runs

| name | base_mean | acc | converged | steps | isr_first | isr_max | n_load_bearing |
|---|---|---|---|---|---|---|---|
| L2_k1_latent_s100 | 0.9986 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s101 | 0.9986 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s102 | 0.9986 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s103 | 0.9986 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s104 | 0.9986 | 0.9998 | True | 250 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s105 | 0.9986 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s100 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s101 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s102 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s103 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s104 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s105 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k2_latent_s100 | 0.9999 | 0.9525 | True | 750 | 0.017 | 0.021 | 0.000 |
| L3_k2_latent_s101 | 0.9999 | 0.9975 | True | 500 | 0.003 | 0.003 | 0.000 |
| L3_k2_latent_s102 | 0.9999 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k2_latent_s103 | 0.9999 | 0.9980 | True | 500 | 0.001 | 0.001 | 0.000 |
| L3_k2_latent_s104 | 0.9999 | 0.9990 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k2_latent_s105 | 0.9999 | 0.9978 | True | 500 | 0.000 | 0.002 | 0.000 |
| L4_k1_latent_s100 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s101 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s102 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s103 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s104 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s105 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k2_latent_s100 | 0.9999 | 0.9980 | True | 500 | 0.837 | 0.837 | 2.000 |
| L4_k2_latent_s101 | 0.9999 | 0.9760 | True | 500 | 0.275 | 0.275 | 0.000 |
| L4_k2_latent_s102 | 0.9999 | 0.9995 | True | 750 | 0.000 | 0.000 | 0.000 |
| L4_k2_latent_s103 | 0.9999 | 0.9980 | True | 750 | 0.001 | 0.002 | 0.000 |
| L4_k2_latent_s104 | 0.9999 | 0.9978 | True | 500 | 0.000 | 0.001 | 0.000 |
| L4_k2_latent_s105 | 0.9999 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L4_k3_latent_s100 | 0.9968 | 0.9555 | True | 2000 | 0.015 | 0.021 | 0.000 |
| L4_k3_latent_s101 | 0.9968 | 0.9998 | True | 1000 | 0.000 | 0.001 | 0.000 |
| L4_k3_latent_s102 | 0.9968 | 0.9998 | True | 1000 | 0.001 | 0.002 | 0.000 |
| L4_k3_latent_s103 | 0.9968 | 0.9960 | True | 1000 | 0.997 | 0.997 | 2.000 |
| L4_k3_latent_s104 | 0.9968 | 0.9988 | True | 1000 | 0.024 | 0.147 | 0.000 |
| L4_k3_latent_s105 | 0.9968 | 0.9992 | True | 1000 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s100 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s101 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s102 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s103 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s104 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s105 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s100 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s101 | 1.0000 | 0.9765 | True | 500 | 0.008 | 0.008 | 0.000 |
| L6_k2_latent_s102 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s103 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s104 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s105 | 1.0000 | 1.0000 | True | 500 | 0.043 | 0.043 | 0.000 |
| L6_k3_latent_s100 | 0.9907 | 0.9985 | True | 1000 | 0.002 | 0.002 | 0.000 |
| L6_k3_latent_s101 | 0.9907 | 0.9952 | True | 1000 | 0.002 | 0.004 | 0.000 |
| L6_k3_latent_s102 | 0.9907 | 0.9968 | True | 1000 | 0.000 | 0.002 | 0.000 |
| L6_k3_latent_s103 | 0.9907 | 0.9990 | True | 1000 | 0.001 | 0.001 | 0.000 |
| L6_k3_latent_s104 | 0.9907 | 0.9975 | True | 1000 | 0.192 | 0.994 | 1.000 |
| L6_k3_latent_s105 | 0.9907 | 0.9825 | True | 750 | 0.035 | 0.886 | 1.000 |
| L6_k4_latent_s100 | 0.9747 | 0.9870 | True | 1750 | 0.013 | 0.949 | 1.000 |
| L6_k4_latent_s101 | 0.9747 | 0.9940 | True | 1750 | 0.002 | 0.005 | 0.000 |
| L6_k4_latent_s102 | 0.9747 | 0.9955 | True | 1250 | 0.209 | 0.739 | 2.000 |
| L6_k4_latent_s103 | 0.9747 | 0.9995 | True | 1000 | 1.000 | 1.000 | 3.000 |
| L6_k4_latent_s104 | 0.9747 | 0.9988 | True | 1250 | 0.021 | 0.558 | 1.000 |
| L6_k4_latent_s105 | 0.9747 | 0.9895 | True | 2250 | 0.812 | 0.812 | 1.000 |

## All baseline runs

| name | acc | chance | steps |
|---|---|---|---|
| L2_k1_baseline_s100 | 1.000 | 0.274 | 250 |
| L2_k1_baseline_s101 | 1.000 | 0.274 | 250 |
| L2_k1_baseline_s102 | 1.000 | 0.274 | 250 |
| L2_k1_baseline_s103 | 1.000 | 0.274 | 250 |
| L2_k1_baseline_s104 | 1.000 | 0.274 | 500 |
| L2_k1_baseline_s105 | 0.992 | 0.274 | 250 |
| L3_k1_baseline_s100 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s101 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s102 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s103 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s104 | 1.000 | 0.274 | 500 |
| L3_k1_baseline_s105 | 1.000 | 0.274 | 250 |
| L3_k2_baseline_s100 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s101 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s102 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s103 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s104 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s105 | 1.000 | 0.368 | 500 |
| L4_k1_baseline_s100 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s101 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s102 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s103 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s104 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s105 | 1.000 | 0.274 | 250 |
| L4_k2_baseline_s100 | 1.000 | 0.368 | 500 |
| L4_k2_baseline_s101 | 1.000 | 0.368 | 500 |
| L4_k2_baseline_s102 | 1.000 | 0.368 | 500 |
| L4_k2_baseline_s103 | 1.000 | 0.368 | 500 |
| L4_k2_baseline_s104 | 1.000 | 0.368 | 500 |
| L4_k2_baseline_s105 | 1.000 | 0.368 | 500 |
| L4_k3_baseline_s100 | 1.000 | 0.439 | 1000 |
| L4_k3_baseline_s101 | 0.989 | 0.439 | 1000 |
| L4_k3_baseline_s102 | 0.995 | 0.439 | 1000 |
| L4_k3_baseline_s103 | 1.000 | 0.439 | 1250 |
| L4_k3_baseline_s104 | 0.998 | 0.439 | 750 |
| L4_k3_baseline_s105 | 0.999 | 0.439 | 1000 |
| L6_k1_baseline_s100 | 1.000 | 0.274 | 250 |
| L6_k1_baseline_s101 | 1.000 | 0.274 | 250 |
| L6_k1_baseline_s102 | 1.000 | 0.274 | 250 |
| L6_k1_baseline_s103 | 1.000 | 0.274 | 250 |
| L6_k1_baseline_s104 | 1.000 | 0.274 | 500 |
| L6_k1_baseline_s105 | 1.000 | 0.274 | 250 |
| L6_k2_baseline_s100 | 1.000 | 0.368 | 500 |
| L6_k2_baseline_s101 | 1.000 | 0.368 | 500 |
| L6_k2_baseline_s102 | 1.000 | 0.368 | 500 |
| L6_k2_baseline_s103 | 1.000 | 0.368 | 500 |
| L6_k2_baseline_s104 | 1.000 | 0.368 | 500 |
| L6_k2_baseline_s105 | 1.000 | 0.368 | 500 |
| L6_k3_baseline_s100 | 0.998 | 0.439 | 1000 |
| L6_k3_baseline_s101 | 0.977 | 0.439 | 1000 |
| L6_k3_baseline_s102 | 0.990 | 0.439 | 750 |
| L6_k3_baseline_s103 | 0.992 | 0.439 | 1000 |
| L6_k3_baseline_s104 | 0.997 | 0.439 | 1000 |
| L6_k3_baseline_s105 | 0.991 | 0.439 | 1000 |
| L6_k4_baseline_s100 | 0.997 | 0.477 | 1750 |
| L6_k4_baseline_s101 | 0.992 | 0.477 | 1500 |
| L6_k4_baseline_s102 | 0.930 | 0.477 | 2750 |
| L6_k4_baseline_s103 | 0.986 | 0.477 | 2000 |
| L6_k4_baseline_s104 | 0.990 | 0.477 | 1500 |
| L6_k4_baseline_s105 | 0.955 | 0.477 | 1500 |
