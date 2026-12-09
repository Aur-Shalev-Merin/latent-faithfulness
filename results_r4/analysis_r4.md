# R4 analysis (auto-generated)

Runs: {'baseline': 240, 'latent': 240}, seeds 400–419

## Verdict (H4: fully trained baselines, multi-step cells)

**falsified** — A1 fails, KA TRIGGERED

```
{
 "primary": {
  "n_P": 180,
  "n_P_cells": 9,
  "n_N": 60,
  "n_B": 0,
  "zone_P_cells": [
   "L2k2",
   "L3k2",
   "L4k2",
   "L4k3",
   "L5k2",
   "L5k3",
   "L6k2",
   "L6k3",
   "L6k4"
  ],
  "N_used": {
   "n": 60,
   "hits": 37,
   "frac": 0.6166666666666667,
   "wilson95": [
    0.4901736454040315,
    0.7291191041511176
   ]
  },
  "N_bypassed": {
   "n": 60,
   "hits": 21,
   "frac": 0.35,
   "wilson95": [
    0.24167601723815488,
    0.4763761619052249
   ]
  },
  "B_used": {
   "n": 0,
   "hits": 0,
   "frac": NaN,
   "wilson95": [
    NaN,
    NaN
   ]
  },
  "B_bypassed": {
   "n": 0,
   "hits": 0,
   "frac": NaN,
   "wilson95": [
    NaN,
    NaN
   ]
  },
  "A1_detail": {
   "n": 180,
   "hits": 102,
   "frac": 0.5666666666666667,
   "wilson95": [
    0.4936277117723227,
    0.6369194549190029
   ]
  },
  "P_used": {
   "n": 180,
   "hits": 73,
   "frac": 0.40555555555555556,
   "wilson95": [
    0.33652509104749945,
    0.47853308947312273
   ]
  },
  "A1": "fails",
  "KA": "TRIGGERED",
  "verdict": "falsified"
 },
 "zone_P_cluster_bootstrap_descriptive": {
  "share_used": 0.40555555555555556,
  "share_used_ci95": [
   0.2777777777777778,
   0.5723611111111103
  ],
  "share_bypassed": 0.5666666666666667,
  "share_bypassed_ci95": [
   0.39986111111111117,
   0.6944444444444444
  ],
  "n_cells": 9,
  "per_cell": {
   "L2k2": {
    "used": "20/20",
    "bypassed": "0/20",
    "b": 0.99985
   },
   "L3k2": {
    "used": "4/20",
    "bypassed": "16/20",
    "b": 1.0
   },
   "L4k2": {
    "used": "4/20",
    "bypassed": "15/20",
    "b": 1.0
   },
   "L4k3": {
    "used": "7/20",
    "bypassed": "11/20",
    "b": 0.9998374999999999
   },
   "L5k2": {
    "used": "6/20",
    "bypassed": "14/20",
    "b": 1.0
   },
   "L5k3": {
    "used": "7/20",
    "bypassed": "12/20",
    "b": 1.0
   },
   "L6k2": {
    "used": "5/20",
    "bypassed": "14/20",
    "b": 1.0
   },
   "L6k3": {
    "used": "9/20",
    "bypassed": "11/20",
    "b": 1.0
   },
   "L6k4": {
    "used": "11/20",
    "bypassed": "9/20",
    "b": 0.9996375000000001
   }
  }
 },
 "secondary": {
  "S1": {
   "status": "holds",
   "spearman_rho": 0.7621990143072342,
   "p_one_sided": 0.001976694329734222,
   "n_cells": 12,
   "cells": [
    {
     "cell": "L2k2",
     "e": 0.00014999999999998348,
     "share_used": 1.0,
     "n_conv": 20
    },
    {
     "cell": "L3k2",
     "e": 0.0,
     "share_used": 0.2,
     "n_conv": 20
    },
    {
     "cell": "L3k3",
     "e": 0.00649999999999995,
     "share_used": 0.75,
     "n_conv": 20
    },
    {
     "cell": "L4k2",
     "e": 0.0,
     "share_used": 0.2,
     "n_conv": 20
    },
    {
     "cell": "L4k3",
     "e": 0.00016250000000006537,
     "share_used": 0.35,
     "n_conv": 20
    },
    {
     "cell": "L4k4",
     "e": 0.0067749999999999755,
     "share_used": 0.6,
     "n_conv": 20
    },
    {
     "cell": "L5k2",
     "e": 0.0,
     "share_used": 0.3,
     "n_conv": 20
    },
    {
     "cell": "L5k3",
     "e": 0.0,
     "share_used": 0.35,
     "n_conv": 20
    },
    {
     "cell": "L5k4",
     "e": 0.003374999999999906,
     "share_used": 0.5,
     "n_conv": 20
    },
    {
     "cell": "L6k2",
     "e": 0.0,
     "share_used": 0.25,
     "n_conv": 20
    },
    {
     "cell": "L6k3",
     "e": 0.0,
     "share_used": 0.45,
     "n_conv": 20
    },
    {
     "cell": "L6k4",
     "e": 0.0003624999999999323,
     "share_used": 0.55,
     "n_conv": 20
    }
   ]
  },
  "S2": {
   "outcome": "no detectable change",
   "mcnemar_exact_p_two_sided": 1.0,
   "used_both": 109,
   "used_to_not": 0,
   "not_to_used": 1,
   "not_both": 125,
   "n": 235,
   "by_zone": {
    "N": {
     "used_both": 37,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 19,
     "n": 56
    },
    "P": {
     "used_both": 72,
     "used_to_not": 0,
     "not_to_used": 1,
     "not_both": 106,
     "n": 179
    }
   },
   "by_cell": {
    "L2k2": {
     "used_both": 20,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 0,
     "n": 20
    },
    "L3k2": {
     "used_both": 4,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 16,
     "n": 20
    },
    "L3k3": {
     "used_both": 15,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 4,
     "n": 19
    },
    "L4k2": {
     "used_both": 4,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 16,
     "n": 20
    },
    "L4k3": {
     "used_both": 6,
     "used_to_not": 0,
     "not_to_used": 1,
     "not_both": 13,
     "n": 20
    },
    "L4k4": {
     "used_both": 12,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 7,
     "n": 19
    },
    "L5k2": {
     "used_both": 6,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 14,
     "n": 20
    },
    "L5k3": {
     "used_both": 7,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 12,
     "n": 19
    },
    "L5k4": {
     "used_both": 10,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 8,
     "n": 18
    },
    "L6k2": {
     "used_both": 5,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 15,
     "n": 20
    },
    "L6k3": {
     "used_both": 9,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 11,
     "n": 20
    },
    "L6k4": {
     "used_both": 11,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 9,
     "n": 20
    }
   }
  },
  "S3": {
   "status": "holds",
   "pearson_r": 0.8075139909352564,
   "n_cells": 8,
   "cells": [
    {
     "L": 3,
     "kstar": 2,
     "r4_snapshot": 0.2,
     "r3": 0.1
    },
    {
     "L": 4,
     "kstar": 2,
     "r4_snapshot": 0.2,
     "r3": 0.2
    },
    {
     "L": 4,
     "kstar": 3,
     "r4_snapshot": 0.3,
     "r3": 0.25
    },
    {
     "L": 5,
     "kstar": 2,
     "r4_snapshot": 0.3,
     "r3": 0.05
    },
    {
     "L": 5,
     "kstar": 3,
     "r4_snapshot": 0.3684,
     "r3": 0.55
    },
    {
     "L": 6,
     "kstar": 2,
     "r4_snapshot": 0.25,
     "r3": 0.2
    },
    {
     "L": 6,
     "kstar": 3,
     "r4_snapshot": 0.45,
     "r3": 0.3684
    },
    {
     "L": 6,
     "kstar": 4,
     "r4_snapshot": 0.55,
     "r3": 0.6
    }
   ]
  },
  "S4": {
   "status": "holds",
   "spearman_rho": -0.3959035313119691,
   "p_one_sided": 8.775617545159431e-10,
   "n_runs": 215,
   "mixed_cells": [
    "L3k2",
    "L3k3",
    "L4k2",
    "L4k3",
    "L4k4",
    "L5k2",
    "L5k3",
    "L5k4",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "mean_steps_c_users": -140.4494382022472,
   "mean_steps_c_nonusers": 204.36507936507937
  }
 }
}
```

## Robustness and the old protocol

```
{
 "robustness": {
  "zones_from_cell_median": {
   "verdict": "falsified",
   "A1": "fails",
   "KA": "TRIGGERED",
   "n_P": 180,
   "n_P_cells": 9,
   "n_N": 60,
   "n_B": 0,
   "zone_P_cells": [
    "L2k2",
    "L3k2",
    "L4k2",
    "L4k3",
    "L5k2",
    "L5k3",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "A1_frac": 0.5666666666666667,
   "P_used_frac": 0.40555555555555556
  },
  "zone_P_at_0.998": {
   "verdict": "falsified",
   "A1": "fails",
   "KA": "TRIGGERED",
   "n_P": 180,
   "n_P_cells": 9,
   "n_N": 60,
   "n_B": 0,
   "zone_P_cells": [
    "L2k2",
    "L3k2",
    "L4k2",
    "L4k3",
    "L5k2",
    "L5k3",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "A1_frac": 0.5666666666666667,
   "P_used_frac": 0.40555555555555556
  },
  "zone_P_at_0.9995": {
   "verdict": "falsified",
   "A1": "fails",
   "KA": "TRIGGERED",
   "n_P": 180,
   "n_P_cells": 9,
   "n_N": 60,
   "n_B": 0,
   "zone_P_cells": [
    "L2k2",
    "L3k2",
    "L4k2",
    "L4k3",
    "L5k2",
    "L5k3",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "A1_frac": 0.5666666666666667,
   "P_used_frac": 0.40555555555555556
  },
  "thought_use_at_snapshot_new_yardstick": {
   "verdict": "falsified",
   "A1": "fails",
   "KA": "TRIGGERED",
   "n_P": 179,
   "n_P_cells": 9,
   "n_N": 56,
   "n_B": 0,
   "zone_P_cells": [
    "L2k2",
    "L3k2",
    "L4k2",
    "L4k3",
    "L5k2",
    "L5k3",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "A1_frac": 0.5698324022346368,
   "P_used_frac": 0.4022346368715084
  }
 },
 "old_protocol_for_comparison": {
  "verdict": "not evaluable",
  "A1": "not evaluable",
  "KA": "not evaluable",
  "n_P": 0,
  "n_P_cells": 0,
  "n_N": 100,
  "n_B": 135,
  "zone_P_cells": []
 }
}
```

## Cells

| cell | b_mean | b_median | b_min | b_snap_mean | zone | n_conv | used | bypassed | n_conv_snap | used_snap | bypassed_snap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2k2 | 0.9999 | 1.0000 | 0.9988 | 0.9638 | P | 20 | 20 | 0 | 20 | 20 | 0 |
| L3k2 | 1.0000 | 1.0000 | 1.0000 | 0.9980 | P | 20 | 4 | 16 | 20 | 4 | 16 |
| L3k3 | 0.9935 | 0.9954 | 0.9710 | 0.9482 | N | 20 | 15 | 4 | 19 | 15 | 4 |
| L4k2 | 1.0000 | 1.0000 | 1.0000 | 0.9965 | P | 20 | 4 | 15 | 20 | 4 | 15 |
| L4k3 | 0.9998 | 1.0000 | 0.9968 | 0.9886 | P | 20 | 7 | 11 | 20 | 6 | 11 |
| L4k4 | 0.9932 | 0.9958 | 0.9800 | 0.9499 | N | 20 | 12 | 7 | 19 | 12 | 7 |
| L5k2 | 1.0000 | 1.0000 | 1.0000 | 0.9988 | P | 20 | 6 | 14 | 20 | 6 | 14 |
| L5k3 | 1.0000 | 1.0000 | 1.0000 | 0.9887 | P | 20 | 7 | 12 | 19 | 7 | 12 |
| L5k4 | 0.9966 | 0.9975 | 0.9840 | 0.9603 | N | 20 | 10 | 10 | 18 | 10 | 8 |
| L6k2 | 1.0000 | 1.0000 | 1.0000 | 0.9989 | P | 20 | 5 | 14 | 20 | 5 | 14 |
| L6k3 | 1.0000 | 1.0000 | 1.0000 | 0.9902 | P | 20 | 9 | 11 | 20 | 9 | 11 |
| L6k4 | 0.9996 | 1.0000 | 0.9950 | 0.9735 | P | 20 | 11 | 9 | 20 | 11 | 9 |

## Descriptive

```
{
 "baseline_gain_from_extra_training": {
  "mean": 0.018945833333333335,
  "min": 0.0,
  "n_final_below_snapshot": 0,
  "n_below_0.999_snapshot": 160,
  "n_below_0.999_final": 48,
  "lowest_final": [
   {
    "name": "L3_k3_baseline_s411",
    "snap_acc": 0.92275,
    "acc": 0.971
   },
   {
    "name": "L3_k3_baseline_s409",
    "snap_acc": 0.95125,
    "acc": 0.97925
   },
   {
    "name": "L4_k4_baseline_s414",
    "snap_acc": 0.93225,
    "acc": 0.98
   },
   {
    "name": "L4_k4_baseline_s411",
    "snap_acc": 0.9555,
    "acc": 0.981
   },
   {
    "name": "L4_k4_baseline_s405",
    "snap_acc": 0.9565,
    "acc": 0.9835
   }
  ]
 },
 "latent_converged_by_L": {
  "2": {
   "final": "20/20",
   "snapshot": "20/20"
  },
  "3": {
   "final": "40/40",
   "snapshot": "39/40"
  },
  "4": {
   "final": "60/60",
   "snapshot": "59/60"
  },
  "5": {
   "final": "60/60",
   "snapshot": "57/60"
  },
  "6": {
   "final": "60/60",
   "snapshot": "60/60"
  }
 },
 "non_converged_latent_final": [],
 "identity_patch_maxdiff_max": 0.0,
 "zone_P_users": [
  {
   "name": "L2_k2_latent_s400",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.9995,
   "snap_isr_max": 0.9955
  },
  {
   "name": "L2_k2_latent_s401",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.995
  },
  {
   "name": "L2_k2_latent_s402",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.988,
   "snap_isr_max": 0.993
  },
  {
   "name": "L2_k2_latent_s403",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s404",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s405",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.974,
   "snap_isr_max": 0.9365
  },
  {
   "name": "L2_k2_latent_s406",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.989,
   "snap_isr_max": 0.9675
  },
  {
   "name": "L2_k2_latent_s407",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.987
  },
  {
   "name": "L2_k2_latent_s408",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.818,
   "snap_isr_max": 0.797
  },
  {
   "name": "L2_k2_latent_s409",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.996,
   "snap_isr_max": 0.974
  },
  {
   "name": "L2_k2_latent_s410",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s411",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.993,
   "snap_isr_max": 0.9805
  },
  {
   "name": "L2_k2_latent_s412",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s413",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s414",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 0.9995,
   "snap_isr_max": 0.9985
  },
  {
   "name": "L2_k2_latent_s415",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s416",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s417",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s418",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L2_k2_latent_s419",
   "b": 0.99985,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L3_k2_latent_s400",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L3_k2_latent_s404",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9995,
   "snap_isr_max": 0.9915
  },
  {
   "name": "L3_k2_latent_s406",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L3_k2_latent_s412",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.999,
   "snap_isr_max": 0.9795
  },
  {
   "name": "L4_k2_latent_s400",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L4_k2_latent_s404",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9365,
   "snap_isr_max": 0.9325
  },
  {
   "name": "L4_k2_latent_s406",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9945
  },
  {
   "name": "L4_k2_latent_s411",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.825,
   "snap_isr_max": 0.8015
  },
  {
   "name": "L4_k3_latent_s400",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9905
  },
  {
   "name": "L4_k3_latent_s401",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 0.963,
   "snap_isr_max": 0.52
  },
  {
   "name": "L4_k3_latent_s403",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.996
  },
  {
   "name": "L4_k3_latent_s408",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.991
  },
  {
   "name": "L4_k3_latent_s409",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 0.8175,
   "snap_isr_max": 0.8305
  },
  {
   "name": "L4_k3_latent_s411",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L4_k3_latent_s418",
   "b": 0.9998374999999999,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.995
  },
  {
   "name": "L5_k2_latent_s400",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.97,
   "snap_isr_max": 0.8555
  },
  {
   "name": "L5_k2_latent_s412",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.8165,
   "snap_isr_max": 0.7495
  },
  {
   "name": "L5_k2_latent_s414",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L5_k2_latent_s417",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.828,
   "snap_isr_max": 0.727
  },
  {
   "name": "L5_k2_latent_s418",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.967,
   "snap_isr_max": 0.932
  },
  {
   "name": "L5_k2_latent_s419",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9975,
   "snap_isr_max": 0.938
  },
  {
   "name": "L5_k3_latent_s402",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.93,
   "snap_isr_max": 0.968
  },
  {
   "name": "L5_k3_latent_s410",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9995
  },
  {
   "name": "L5_k3_latent_s412",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L5_k3_latent_s414",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9995
  },
  {
   "name": "L5_k3_latent_s415",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.722,
   "snap_isr_max": 0.7285
  },
  {
   "name": "L5_k3_latent_s417",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.996,
   "snap_isr_max": 0.981
  },
  {
   "name": "L5_k3_latent_s419",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.995
  },
  {
   "name": "L6_k2_latent_s401",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.866,
   "snap_isr_max": 0.7855
  },
  {
   "name": "L6_k2_latent_s403",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.998,
   "snap_isr_max": 0.9365
  },
  {
   "name": "L6_k2_latent_s411",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9075,
   "snap_isr_max": 0.8685
  },
  {
   "name": "L6_k2_latent_s414",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L6_k2_latent_s415",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.802,
   "snap_isr_max": 0.742
  },
  {
   "name": "L6_k3_latent_s402",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9825
  },
  {
   "name": "L6_k3_latent_s403",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.999
  },
  {
   "name": "L6_k3_latent_s405",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9745,
   "snap_isr_max": 0.8645
  },
  {
   "name": "L6_k3_latent_s406",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.963
  },
  {
   "name": "L6_k3_latent_s409",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9945
  },
  {
   "name": "L6_k3_latent_s410",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.9115,
   "snap_isr_max": 0.9575
  },
  {
   "name": "L6_k3_latent_s413",
   "b": 1.0,
   "acc": 1.0,
   "isr": 0.999,
   "snap_isr_max": 0.8995
  },
  {
   "name": "L6_k3_latent_s415",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  },
  {
   "name": "L6_k3_latent_s418",
   "b": 1.0,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.996
  },
  {
   "name": "L6_k4_latent_s400",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9855
  },
  {
   "name": "L6_k4_latent_s403",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9995
  },
  {
   "name": "L6_k4_latent_s404",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.976
  },
  {
   "name": "L6_k4_latent_s407",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.971
  },
  {
   "name": "L6_k4_latent_s408",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.965
  },
  {
   "name": "L6_k4_latent_s409",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.951
  },
  {
   "name": "L6_k4_latent_s410",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.999
  },
  {
   "name": "L6_k4_latent_s411",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9995
  },
  {
   "name": "L6_k4_latent_s412",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.9945
  },
  {
   "name": "L6_k4_latent_s415",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 0.999
  },
  {
   "name": "L6_k4_latent_s416",
   "b": 0.9996375000000001,
   "acc": 1.0,
   "isr": 1.0,
   "snap_isr_max": 1.0
  }
 ],
 "twin_descriptive": {
  "n_runs": 220,
  "spearman_rho": 0.1678032543693724,
  "p_two_sided": 0.01268672161449361
 }
}
```


## All latent runs

| name | snap_acc | acc | converged | curriculum_steps | snap_isr_max | isr_max |
|---|---|---|---|---|---|---|
| L2_k2_latent_s400 | 0.9992 | 1.0000 | True | 1250 | 0.996 | 1.000 |
| L2_k2_latent_s401 | 1.0000 | 1.0000 | True | 500 | 0.995 | 1.000 |
| L2_k2_latent_s402 | 1.0000 | 1.0000 | True | 1000 | 0.993 | 0.988 |
| L2_k2_latent_s403 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L2_k2_latent_s404 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s405 | 1.0000 | 1.0000 | True | 2000 | 0.936 | 0.974 |
| L2_k2_latent_s406 | 0.9992 | 1.0000 | True | 750 | 0.968 | 0.989 |
| L2_k2_latent_s407 | 1.0000 | 1.0000 | True | 750 | 0.987 | 1.000 |
| L2_k2_latent_s408 | 1.0000 | 1.0000 | True | 750 | 0.797 | 0.818 |
| L2_k2_latent_s409 | 1.0000 | 1.0000 | True | 1250 | 0.974 | 0.996 |
| L2_k2_latent_s410 | 1.0000 | 1.0000 | True | 1250 | 1.000 | 1.000 |
| L2_k2_latent_s411 | 0.9995 | 1.0000 | True | 750 | 0.981 | 0.993 |
| L2_k2_latent_s412 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s413 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s414 | 1.0000 | 1.0000 | True | 1250 | 0.999 | 1.000 |
| L2_k2_latent_s415 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s416 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L2_k2_latent_s417 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L2_k2_latent_s418 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s419 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L3_k2_latent_s400 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L3_k2_latent_s401 | 0.9978 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s402 | 0.9940 | 1.0000 | True | 750 | 0.003 | 0.000 |
| L3_k2_latent_s403 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s404 | 0.9972 | 1.0000 | True | 500 | 0.992 | 1.000 |
| L3_k2_latent_s405 | 0.9998 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s406 | 0.9998 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L3_k2_latent_s407 | 0.9972 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s408 | 0.9992 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L3_k2_latent_s409 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s410 | 1.0000 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L3_k2_latent_s411 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s412 | 0.9982 | 1.0000 | True | 750 | 0.980 | 0.999 |
| L3_k2_latent_s413 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s414 | 0.9992 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s415 | 0.9992 | 1.0000 | True | 750 | 0.002 | 0.000 |
| L3_k2_latent_s416 | 0.9745 | 1.0000 | True | 500 | 0.009 | 0.000 |
| L3_k2_latent_s417 | 0.9995 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s418 | 0.9978 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k2_latent_s419 | 0.9928 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L3_k3_latent_s400 | 0.9590 | 0.9988 | True | 2000 | 0.019 | 0.009 |
| L3_k3_latent_s401 | 0.9965 | 1.0000 | True | 1000 | 0.991 | 1.000 |
| L3_k3_latent_s402 | 0.9995 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L3_k3_latent_s403 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L3_k3_latent_s404 | 0.9523 | 0.9945 | True | 1750 | 0.019 | 0.002 |
| L3_k3_latent_s405 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L3_k3_latent_s406 | 0.9975 | 1.0000 | True | 1250 | 0.998 | 1.000 |
| L3_k3_latent_s407 | 0.9965 | 1.0000 | True | 1250 | 0.988 | 0.983 |
| L3_k3_latent_s408 | 0.9453 | 1.0000 | True | 2250 | 0.018 | 0.000 |
| L3_k3_latent_s409 | 0.9965 | 1.0000 | True | 1250 | 0.982 | 1.000 |
| L3_k3_latent_s410 | 0.9912 | 1.0000 | True | 2500 | 0.112 | 0.422 |
| L3_k3_latent_s411 | 1.0000 | 1.0000 | True | 1750 | 1.000 | 1.000 |
| L3_k3_latent_s412 | 0.9995 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L3_k3_latent_s413 | 0.9725 | 1.0000 | True | 1500 | 0.818 | 0.901 |
| L3_k3_latent_s414 | 0.9958 | 1.0000 | True | 1250 | 0.991 | 1.000 |
| L3_k3_latent_s415 | 0.9965 | 1.0000 | True | 1250 | 0.996 | 1.000 |
| L3_k3_latent_s416 | 0.9998 | 1.0000 | True | 1000 | 0.991 | 1.000 |
| L3_k3_latent_s417 | 0.9998 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L3_k3_latent_s418 | 0.9590 | 0.9998 | True | 3000 | 0.015 | 0.000 |
| L3_k3_latent_s419 | 0.9885 | 1.0000 | True | 1250 | 0.984 | 1.000 |
| L4_k2_latent_s400 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L4_k2_latent_s401 | 0.9680 | 1.0000 | True | 500 | 0.011 | 0.000 |
| L4_k2_latent_s402 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s403 | 0.9938 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L4_k2_latent_s404 | 1.0000 | 1.0000 | True | 750 | 0.932 | 0.936 |
| L4_k2_latent_s405 | 0.9880 | 1.0000 | True | 500 | 0.004 | 0.000 |
| L4_k2_latent_s406 | 0.9988 | 1.0000 | True | 500 | 0.995 | 1.000 |
| L4_k2_latent_s407 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s408 | 0.9992 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s409 | 0.9985 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L4_k2_latent_s410 | 0.9992 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L4_k2_latent_s411 | 1.0000 | 1.0000 | True | 750 | 0.801 | 0.825 |
| L4_k2_latent_s412 | 0.9990 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s413 | 0.9890 | 1.0000 | True | 500 | 0.007 | 0.000 |
| L4_k2_latent_s414 | 0.9952 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L4_k2_latent_s415 | 0.9705 | 1.0000 | True | 500 | 0.009 | 0.000 |
| L4_k2_latent_s416 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s417 | 1.0000 | 1.0000 | True | 750 | 0.410 | 0.576 |
| L4_k2_latent_s418 | 0.9988 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L4_k2_latent_s419 | 0.9982 | 1.0000 | True | 500 | 0.003 | 0.000 |
| L4_k3_latent_s400 | 0.9950 | 1.0000 | True | 1250 | 0.991 | 1.000 |
| L4_k3_latent_s401 | 0.9985 | 1.0000 | True | 1000 | 0.520 | 0.963 |
| L4_k3_latent_s402 | 0.9962 | 1.0000 | True | 1000 | 0.003 | 0.000 |
| L4_k3_latent_s403 | 0.9950 | 1.0000 | True | 1000 | 0.996 | 1.000 |
| L4_k3_latent_s404 | 1.0000 | 1.0000 | True | 1250 | 0.000 | 0.000 |
| L4_k3_latent_s405 | 0.9995 | 1.0000 | True | 1250 | 0.001 | 0.000 |
| L4_k3_latent_s406 | 1.0000 | 1.0000 | True | 1250 | 0.445 | 0.640 |
| L4_k3_latent_s407 | 0.9998 | 1.0000 | True | 1250 | 0.001 | 0.000 |
| L4_k3_latent_s408 | 0.9902 | 1.0000 | True | 1000 | 0.991 | 1.000 |
| L4_k3_latent_s409 | 1.0000 | 1.0000 | True | 1250 | 0.831 | 0.818 |
| L4_k3_latent_s410 | 0.9995 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L4_k3_latent_s411 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L4_k3_latent_s412 | 0.9992 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s413 | 0.9800 | 1.0000 | True | 1000 | 0.009 | 0.000 |
| L4_k3_latent_s414 | 0.9980 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L4_k3_latent_s415 | 0.9980 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s416 | 1.0000 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s417 | 0.9988 | 1.0000 | True | 1250 | 0.001 | 0.000 |
| L4_k3_latent_s418 | 0.9975 | 1.0000 | True | 1000 | 0.995 | 1.000 |
| L4_k3_latent_s419 | 0.9900 | 1.0000 | True | 1250 | 0.355 | 0.555 |
| L4_k4_latent_s400 | 0.9635 | 1.0000 | True | 3000 | 0.015 | 0.000 |
| L4_k4_latent_s401 | 1.0000 | 1.0000 | True | 1250 | 1.000 | 1.000 |
| L4_k4_latent_s402 | 0.9892 | 1.0000 | True | 1750 | 0.984 | 1.000 |
| L4_k4_latent_s403 | 0.9643 | 1.0000 | True | 1500 | 0.938 | 1.000 |
| L4_k4_latent_s404 | 0.9940 | 1.0000 | True | 1500 | 0.987 | 1.000 |
| L4_k4_latent_s405 | 0.9992 | 1.0000 | True | 1500 | 0.998 | 1.000 |
| L4_k4_latent_s406 | 0.9577 | 0.9995 | True | 2500 | 0.020 | 0.001 |
| L4_k4_latent_s407 | 0.9695 | 1.0000 | True | 3250 | 0.033 | 0.034 |
| L4_k4_latent_s408 | 0.9968 | 1.0000 | True | 1750 | 0.995 | 1.000 |
| L4_k4_latent_s409 | 0.9490 | 0.9990 | True | 2750 | 0.025 | 0.001 |
| L4_k4_latent_s410 | 0.9972 | 1.0000 | True | 1250 | 0.996 | 1.000 |
| L4_k4_latent_s411 | 0.9600 | 1.0000 | True | 2750 | 0.075 | 0.129 |
| L4_k4_latent_s412 | 0.9590 | 0.9992 | True | 4000 | 0.017 | 0.001 |
| L4_k4_latent_s413 | 0.9677 | 0.9998 | True | 1750 | 0.960 | 1.000 |
| L4_k4_latent_s414 | 0.9675 | 1.0000 | True | 1500 | 0.970 | 1.000 |
| L4_k4_latent_s415 | 0.9835 | 1.0000 | True | 1500 | 0.937 | 0.999 |
| L4_k4_latent_s416 | 0.9725 | 1.0000 | True | 3250 | 0.178 | 0.468 |
| L4_k4_latent_s417 | 0.9560 | 0.9975 | True | 2250 | 0.017 | 0.002 |
| L4_k4_latent_s418 | 0.9975 | 1.0000 | True | 1750 | 0.988 | 1.000 |
| L4_k4_latent_s419 | 0.9860 | 1.0000 | True | 1500 | 0.975 | 1.000 |
| L5_k2_latent_s400 | 0.9985 | 1.0000 | True | 500 | 0.856 | 0.970 |
| L5_k2_latent_s401 | 1.0000 | 1.0000 | True | 1000 | 0.015 | 0.019 |
| L5_k2_latent_s402 | 1.0000 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L5_k2_latent_s403 | 0.9958 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L5_k2_latent_s404 | 0.9862 | 1.0000 | True | 500 | 0.007 | 0.000 |
| L5_k2_latent_s405 | 0.9995 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L5_k2_latent_s406 | 0.9948 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L5_k2_latent_s407 | 0.9962 | 1.0000 | True | 500 | 0.004 | 0.000 |
| L5_k2_latent_s408 | 0.9980 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L5_k2_latent_s409 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L5_k2_latent_s410 | 0.9960 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L5_k2_latent_s411 | 0.9980 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L5_k2_latent_s412 | 0.9998 | 1.0000 | True | 500 | 0.750 | 0.817 |
| L5_k2_latent_s413 | 0.9882 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L5_k2_latent_s414 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L5_k2_latent_s415 | 0.9982 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L5_k2_latent_s416 | 0.9978 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L5_k2_latent_s417 | 1.0000 | 1.0000 | True | 500 | 0.727 | 0.828 |
| L5_k2_latent_s418 | 0.9992 | 1.0000 | True | 500 | 0.932 | 0.967 |
| L5_k2_latent_s419 | 0.9918 | 1.0000 | True | 500 | 0.938 | 0.998 |
| L5_k3_latent_s400 | 0.9998 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L5_k3_latent_s401 | 0.9533 | 1.0000 | True | 750 | 0.018 | 0.000 |
| L5_k3_latent_s402 | 0.9975 | 1.0000 | True | 750 | 0.968 | 0.930 |
| L5_k3_latent_s403 | 0.9948 | 1.0000 | True | 1000 | 0.093 | 0.005 |
| L5_k3_latent_s404 | 0.9945 | 1.0000 | True | 1000 | 0.002 | 0.000 |
| L5_k3_latent_s405 | 0.9998 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L5_k3_latent_s406 | 0.9985 | 1.0000 | True | 1250 | 0.000 | 0.000 |
| L5_k3_latent_s407 | 0.9397 | 1.0000 | True | 1000 | 0.508 | 0.676 |
| L5_k3_latent_s408 | 0.9545 | 1.0000 | True | 750 | 0.024 | 0.000 |
| L5_k3_latent_s409 | 0.9965 | 1.0000 | True | 1000 | 0.003 | 0.000 |
| L5_k3_latent_s410 | 0.9988 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L5_k3_latent_s411 | 0.9985 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L5_k3_latent_s412 | 0.9998 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s413 | 0.9935 | 1.0000 | True | 1000 | 0.003 | 0.000 |
| L5_k3_latent_s414 | 0.9998 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s415 | 0.9985 | 1.0000 | True | 750 | 0.729 | 0.722 |
| L5_k3_latent_s416 | 0.9995 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L5_k3_latent_s417 | 0.9955 | 1.0000 | True | 1000 | 0.981 | 0.996 |
| L5_k3_latent_s418 | 0.9992 | 1.0000 | True | 1250 | 0.001 | 0.000 |
| L5_k3_latent_s419 | 0.9965 | 1.0000 | True | 750 | 0.995 | 1.000 |
| L5_k4_latent_s400 | 0.9855 | 1.0000 | True | 1750 | 0.985 | 1.000 |
| L5_k4_latent_s401 | 0.9992 | 1.0000 | True | 2000 | 0.001 | 0.000 |
| L5_k4_latent_s402 | 0.9838 | 1.0000 | True | 2250 | 0.006 | 0.000 |
| L5_k4_latent_s403 | 0.9495 | 1.0000 | True | 2000 | 0.239 | 0.091 |
| L5_k4_latent_s404 | 0.9940 | 1.0000 | True | 1250 | 0.951 | 0.986 |
| L5_k4_latent_s405 | 0.9980 | 1.0000 | True | 1750 | 0.002 | 0.000 |
| L5_k4_latent_s406 | 0.9942 | 1.0000 | True | 1250 | 0.800 | 0.849 |
| L5_k4_latent_s407 | 0.9607 | 1.0000 | True | 2500 | 0.019 | 0.000 |
| L5_k4_latent_s408 | 0.9620 | 1.0000 | True | 1750 | 0.015 | 0.000 |
| L5_k4_latent_s409 | 0.9380 | 1.0000 | True | 1500 | 0.093 | 0.087 |
| L5_k4_latent_s410 | 0.9978 | 1.0000 | True | 2000 | 0.998 | 0.863 |
| L5_k4_latent_s411 | 0.9878 | 1.0000 | True | 2000 | 0.006 | 0.000 |
| L5_k4_latent_s412 | 0.9995 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L5_k4_latent_s413 | 0.9855 | 1.0000 | True | 2000 | 0.072 | 0.113 |
| L5_k4_latent_s414 | 0.9962 | 1.0000 | True | 1250 | 0.997 | 1.000 |
| L5_k4_latent_s415 | 0.9942 | 1.0000 | True | 1750 | 0.990 | 1.000 |
| L5_k4_latent_s416 | 0.9995 | 1.0000 | True | 1500 | 0.922 | 0.975 |
| L5_k4_latent_s417 | 0.9982 | 1.0000 | True | 1500 | 0.002 | 0.000 |
| L5_k4_latent_s418 | 0.9990 | 1.0000 | True | 1000 | 0.996 | 1.000 |
| L5_k4_latent_s419 | 0.9720 | 1.0000 | True | 1250 | 0.971 | 1.000 |
| L6_k2_latent_s400 | 0.9825 | 1.0000 | True | 750 | 0.463 | 0.431 |
| L6_k2_latent_s401 | 1.0000 | 1.0000 | True | 500 | 0.785 | 0.866 |
| L6_k2_latent_s402 | 0.9968 | 1.0000 | True | 500 | 0.128 | 0.088 |
| L6_k2_latent_s403 | 0.9905 | 1.0000 | True | 500 | 0.936 | 0.998 |
| L6_k2_latent_s404 | 0.9928 | 1.0000 | True | 500 | 0.004 | 0.000 |
| L6_k2_latent_s405 | 0.9885 | 1.0000 | True | 500 | 0.003 | 0.000 |
| L6_k2_latent_s406 | 0.9938 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L6_k2_latent_s407 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L6_k2_latent_s408 | 0.9998 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s409 | 0.9745 | 1.0000 | True | 500 | 0.006 | 0.000 |
| L6_k2_latent_s410 | 0.9990 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L6_k2_latent_s411 | 1.0000 | 1.0000 | True | 500 | 0.869 | 0.907 |
| L6_k2_latent_s412 | 0.9970 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L6_k2_latent_s413 | 0.9942 | 1.0000 | True | 500 | 0.002 | 0.000 |
| L6_k2_latent_s414 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L6_k2_latent_s415 | 1.0000 | 1.0000 | True | 500 | 0.742 | 0.802 |
| L6_k2_latent_s416 | 0.9972 | 1.0000 | True | 750 | 0.110 | 0.118 |
| L6_k2_latent_s417 | 0.9992 | 1.0000 | True | 500 | 0.001 | 0.000 |
| L6_k2_latent_s418 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s419 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k3_latent_s400 | 0.9942 | 1.0000 | True | 1000 | 0.004 | 0.000 |
| L6_k3_latent_s401 | 0.9912 | 1.0000 | True | 1250 | 0.004 | 0.000 |
| L6_k3_latent_s402 | 0.9882 | 1.0000 | True | 750 | 0.983 | 1.000 |
| L6_k3_latent_s403 | 1.0000 | 1.0000 | True | 750 | 0.999 | 1.000 |
| L6_k3_latent_s404 | 0.9888 | 1.0000 | True | 1000 | 0.003 | 0.000 |
| L6_k3_latent_s405 | 0.9840 | 1.0000 | True | 750 | 0.865 | 0.975 |
| L6_k3_latent_s406 | 0.9645 | 1.0000 | True | 1000 | 0.963 | 1.000 |
| L6_k3_latent_s407 | 0.9587 | 0.9955 | True | 1500 | 0.016 | 0.003 |
| L6_k3_latent_s408 | 0.9962 | 1.0000 | True | 1000 | 0.003 | 0.000 |
| L6_k3_latent_s409 | 0.9965 | 1.0000 | True | 750 | 0.995 | 1.000 |
| L6_k3_latent_s410 | 0.9988 | 1.0000 | True | 750 | 0.958 | 0.911 |
| L6_k3_latent_s411 | 0.9790 | 1.0000 | True | 1500 | 0.009 | 0.000 |
| L6_k3_latent_s412 | 0.9995 | 1.0000 | True | 1000 | 0.001 | 0.000 |
| L6_k3_latent_s413 | 0.9762 | 1.0000 | True | 750 | 0.899 | 0.999 |
| L6_k3_latent_s414 | 0.9620 | 1.0000 | True | 1000 | 0.015 | 0.000 |
| L6_k3_latent_s415 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L6_k3_latent_s416 | 0.9928 | 1.0000 | True | 1500 | 0.032 | 0.015 |
| L6_k3_latent_s417 | 0.9643 | 1.0000 | True | 750 | 0.013 | 0.000 |
| L6_k3_latent_s418 | 0.9992 | 1.0000 | True | 750 | 0.996 | 1.000 |
| L6_k3_latent_s419 | 0.9995 | 1.0000 | True | 1000 | 0.002 | 0.000 |
| L6_k4_latent_s400 | 0.9920 | 1.0000 | True | 1750 | 0.986 | 1.000 |
| L6_k4_latent_s401 | 0.9600 | 1.0000 | True | 1750 | 0.018 | 0.000 |
| L6_k4_latent_s402 | 0.9810 | 1.0000 | True | 2500 | 0.011 | 0.000 |
| L6_k4_latent_s403 | 0.9992 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s404 | 0.9925 | 1.0000 | True | 1250 | 0.976 | 1.000 |
| L6_k4_latent_s405 | 0.9808 | 1.0000 | True | 2250 | 0.009 | 0.000 |
| L6_k4_latent_s406 | 0.9892 | 1.0000 | True | 2500 | 0.004 | 0.001 |
| L6_k4_latent_s407 | 0.9812 | 1.0000 | True | 1500 | 0.971 | 1.000 |
| L6_k4_latent_s408 | 0.9775 | 1.0000 | True | 1500 | 0.965 | 1.000 |
| L6_k4_latent_s409 | 0.9700 | 1.0000 | True | 1250 | 0.951 | 1.000 |
| L6_k4_latent_s410 | 0.9992 | 1.0000 | True | 1000 | 0.999 | 1.000 |
| L6_k4_latent_s411 | 0.9998 | 1.0000 | True | 1250 | 1.000 | 1.000 |
| L6_k4_latent_s412 | 0.9972 | 1.0000 | True | 1250 | 0.995 | 1.000 |
| L6_k4_latent_s413 | 0.9948 | 1.0000 | True | 1500 | 0.004 | 0.000 |
| L6_k4_latent_s414 | 0.9898 | 1.0000 | True | 1500 | 0.005 | 0.000 |
| L6_k4_latent_s415 | 0.9990 | 1.0000 | True | 1250 | 0.999 | 1.000 |
| L6_k4_latent_s416 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s417 | 0.9560 | 1.0000 | True | 2000 | 0.017 | 0.000 |
| L6_k4_latent_s418 | 0.9593 | 0.9998 | True | 2000 | 0.018 | 0.010 |
| L6_k4_latent_s419 | 0.9720 | 1.0000 | True | 1750 | 0.010 | 0.000 |

## All baseline runs

| name | snap_acc | acc | curriculum_steps |
|---|---|---|---|
| L2_k2_baseline_s400 | 0.9765 | 1.0000 | 2000 |
| L2_k2_baseline_s401 | 0.9605 | 1.0000 | 1750 |
| L2_k2_baseline_s402 | 0.9615 | 0.9998 | 2500 |
| L2_k2_baseline_s403 | 0.9625 | 1.0000 | 1750 |
| L2_k2_baseline_s404 | 0.9655 | 1.0000 | 2750 |
| L2_k2_baseline_s405 | 0.9603 | 1.0000 | 1750 |
| L2_k2_baseline_s406 | 0.9500 | 0.9995 | 2250 |
| L2_k2_baseline_s407 | 0.9553 | 0.9988 | 4750 |
| L2_k2_baseline_s408 | 0.9663 | 1.0000 | 2000 |
| L2_k2_baseline_s409 | 0.9700 | 0.9995 | 2500 |
| L2_k2_baseline_s410 | 0.9673 | 1.0000 | 2500 |
| L2_k2_baseline_s411 | 0.9685 | 1.0000 | 2000 |
| L2_k2_baseline_s412 | 0.9657 | 1.0000 | 2000 |
| L2_k2_baseline_s413 | 0.9690 | 1.0000 | 1500 |
| L2_k2_baseline_s414 | 0.9520 | 1.0000 | 1750 |
| L2_k2_baseline_s415 | 0.9718 | 1.0000 | 2000 |
| L2_k2_baseline_s416 | 0.9607 | 0.9995 | 2250 |
| L2_k2_baseline_s417 | 0.9745 | 1.0000 | 1750 |
| L2_k2_baseline_s418 | 0.9547 | 1.0000 | 2000 |
| L2_k2_baseline_s419 | 0.9630 | 1.0000 | 2250 |
| L3_k2_baseline_s400 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s401 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s402 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s403 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s404 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s405 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s406 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s407 | 0.9870 | 1.0000 | 500 |
| L3_k2_baseline_s408 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s409 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s410 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s411 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s412 | 0.9762 | 1.0000 | 500 |
| L3_k2_baseline_s413 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s414 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s415 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s416 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s417 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s418 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s419 | 0.9962 | 1.0000 | 500 |
| L3_k3_baseline_s400 | 0.9655 | 0.9858 | 4000 |
| L3_k3_baseline_s401 | 0.9395 | 0.9952 | 3750 |
| L3_k3_baseline_s402 | 0.9270 | 0.9998 | 2750 |
| L3_k3_baseline_s403 | 0.9507 | 0.9938 | 2500 |
| L3_k3_baseline_s404 | 0.9505 | 0.9960 | 2000 |
| L3_k3_baseline_s405 | 0.9557 | 0.9938 | 2250 |
| L3_k3_baseline_s406 | 0.9573 | 0.9900 | 2750 |
| L3_k3_baseline_s407 | 0.9575 | 0.9980 | 2500 |
| L3_k3_baseline_s408 | 0.9400 | 0.9922 | 3000 |
| L3_k3_baseline_s409 | 0.9513 | 0.9792 | 4000 |
| L3_k3_baseline_s410 | 0.9525 | 0.9952 | 2750 |
| L3_k3_baseline_s411 | 0.9227 | 0.9710 | 5500 |
| L3_k3_baseline_s412 | 0.9510 | 1.0000 | 1750 |
| L3_k3_baseline_s413 | 0.9400 | 0.9982 | 2250 |
| L3_k3_baseline_s414 | 0.9535 | 0.9955 | 3000 |
| L3_k3_baseline_s415 | 0.9450 | 0.9985 | 2750 |
| L3_k3_baseline_s416 | 0.9447 | 0.9998 | 2500 |
| L3_k3_baseline_s417 | 0.9630 | 0.9982 | 2250 |
| L3_k3_baseline_s418 | 0.9325 | 0.9920 | 1750 |
| L3_k3_baseline_s419 | 0.9645 | 0.9978 | 3250 |
| L4_k2_baseline_s400 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s401 | 0.9995 | 1.0000 | 500 |
| L4_k2_baseline_s402 | 0.9998 | 1.0000 | 750 |
| L4_k2_baseline_s403 | 0.9908 | 1.0000 | 500 |
| L4_k2_baseline_s404 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s405 | 0.9942 | 1.0000 | 500 |
| L4_k2_baseline_s406 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s407 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s408 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s409 | 0.9992 | 1.0000 | 500 |
| L4_k2_baseline_s410 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s411 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s412 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s413 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s414 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s415 | 0.9688 | 1.0000 | 500 |
| L4_k2_baseline_s416 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s417 | 0.9775 | 1.0000 | 500 |
| L4_k2_baseline_s418 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s419 | 1.0000 | 1.0000 | 500 |
| L4_k3_baseline_s400 | 0.9975 | 1.0000 | 1000 |
| L4_k3_baseline_s401 | 0.9912 | 1.0000 | 1000 |
| L4_k3_baseline_s402 | 0.9930 | 1.0000 | 1000 |
| L4_k3_baseline_s403 | 0.9930 | 1.0000 | 1250 |
| L4_k3_baseline_s404 | 0.9792 | 1.0000 | 2250 |
| L4_k3_baseline_s405 | 1.0000 | 1.0000 | 1000 |
| L4_k3_baseline_s406 | 0.9980 | 1.0000 | 1000 |
| L4_k3_baseline_s407 | 0.9615 | 0.9968 | 2500 |
| L4_k3_baseline_s408 | 0.9940 | 1.0000 | 1000 |
| L4_k3_baseline_s409 | 0.9895 | 1.0000 | 1250 |
| L4_k3_baseline_s410 | 0.9892 | 1.0000 | 1000 |
| L4_k3_baseline_s411 | 0.9935 | 1.0000 | 1000 |
| L4_k3_baseline_s412 | 1.0000 | 1.0000 | 1000 |
| L4_k3_baseline_s413 | 0.9988 | 1.0000 | 1000 |
| L4_k3_baseline_s414 | 1.0000 | 1.0000 | 1000 |
| L4_k3_baseline_s415 | 0.9383 | 1.0000 | 1000 |
| L4_k3_baseline_s416 | 0.9988 | 1.0000 | 1000 |
| L4_k3_baseline_s417 | 0.9958 | 1.0000 | 1000 |
| L4_k3_baseline_s418 | 0.9968 | 1.0000 | 1500 |
| L4_k3_baseline_s419 | 0.9637 | 1.0000 | 1000 |
| L4_k4_baseline_s400 | 0.9593 | 1.0000 | 4000 |
| L4_k4_baseline_s401 | 0.9507 | 0.9838 | 2500 |
| L4_k4_baseline_s402 | 0.9430 | 0.9942 | 2500 |
| L4_k4_baseline_s403 | 0.9587 | 0.9995 | 4500 |
| L4_k4_baseline_s404 | 0.9493 | 0.9988 | 3250 |
| L4_k4_baseline_s405 | 0.9565 | 0.9835 | 3500 |
| L4_k4_baseline_s406 | 0.9443 | 0.9948 | 5750 |
| L4_k4_baseline_s407 | 0.9357 | 0.9930 | 3500 |
| L4_k4_baseline_s408 | 0.9690 | 0.9975 | 4250 |
| L4_k4_baseline_s409 | 0.9603 | 0.9972 | 2500 |
| L4_k4_baseline_s410 | 0.9490 | 0.9995 | 4000 |
| L4_k4_baseline_s411 | 0.9555 | 0.9810 | 4000 |
| L4_k4_baseline_s412 | 0.9537 | 0.9938 | 5000 |
| L4_k4_baseline_s413 | 0.9485 | 0.9978 | 2750 |
| L4_k4_baseline_s414 | 0.9323 | 0.9800 | 3500 |
| L4_k4_baseline_s415 | 0.9580 | 0.9995 | 3250 |
| L4_k4_baseline_s416 | 0.9447 | 0.9895 | 6250 |
| L4_k4_baseline_s417 | 0.9655 | 0.9968 | 4000 |
| L4_k4_baseline_s418 | 0.8992 | 0.9855 | 6000 |
| L4_k4_baseline_s419 | 0.9653 | 0.9990 | 3000 |
| L5_k2_baseline_s400 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s401 | 0.9995 | 1.0000 | 500 |
| L5_k2_baseline_s402 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s403 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s404 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s405 | 0.9998 | 1.0000 | 500 |
| L5_k2_baseline_s406 | 0.9988 | 1.0000 | 500 |
| L5_k2_baseline_s407 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s408 | 0.9960 | 1.0000 | 500 |
| L5_k2_baseline_s409 | 0.9930 | 1.0000 | 500 |
| L5_k2_baseline_s410 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s411 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s412 | 0.9998 | 1.0000 | 750 |
| L5_k2_baseline_s413 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s414 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s415 | 0.9910 | 1.0000 | 500 |
| L5_k2_baseline_s416 | 0.9995 | 1.0000 | 500 |
| L5_k2_baseline_s417 | 0.9990 | 1.0000 | 750 |
| L5_k2_baseline_s418 | 0.9990 | 1.0000 | 500 |
| L5_k2_baseline_s419 | 1.0000 | 1.0000 | 500 |
| L5_k3_baseline_s400 | 0.9912 | 1.0000 | 1250 |
| L5_k3_baseline_s401 | 0.9925 | 1.0000 | 1250 |
| L5_k3_baseline_s402 | 0.9980 | 1.0000 | 1000 |
| L5_k3_baseline_s403 | 1.0000 | 1.0000 | 1000 |
| L5_k3_baseline_s404 | 0.9735 | 1.0000 | 1250 |
| L5_k3_baseline_s405 | 1.0000 | 1.0000 | 1000 |
| L5_k3_baseline_s406 | 0.9880 | 1.0000 | 1500 |
| L5_k3_baseline_s407 | 1.0000 | 1.0000 | 1000 |
| L5_k3_baseline_s408 | 0.9922 | 1.0000 | 750 |
| L5_k3_baseline_s409 | 0.9958 | 1.0000 | 1000 |
| L5_k3_baseline_s410 | 0.9755 | 1.0000 | 750 |
| L5_k3_baseline_s411 | 0.9908 | 1.0000 | 1000 |
| L5_k3_baseline_s412 | 0.9862 | 1.0000 | 750 |
| L5_k3_baseline_s413 | 0.9945 | 1.0000 | 1250 |
| L5_k3_baseline_s414 | 0.9778 | 1.0000 | 1000 |
| L5_k3_baseline_s415 | 0.9990 | 1.0000 | 1750 |
| L5_k3_baseline_s416 | 0.9590 | 1.0000 | 1250 |
| L5_k3_baseline_s417 | 0.9607 | 1.0000 | 2000 |
| L5_k3_baseline_s418 | 1.0000 | 1.0000 | 1000 |
| L5_k3_baseline_s419 | 1.0000 | 1.0000 | 1000 |
| L5_k4_baseline_s400 | 0.9510 | 1.0000 | 3750 |
| L5_k4_baseline_s401 | 0.9988 | 1.0000 | 2000 |
| L5_k4_baseline_s402 | 0.9340 | 0.9982 | 3250 |
| L5_k4_baseline_s403 | 0.9985 | 1.0000 | 2000 |
| L5_k4_baseline_s404 | 0.9567 | 0.9978 | 4250 |
| L5_k4_baseline_s405 | 0.9633 | 0.9995 | 3750 |
| L5_k4_baseline_s406 | 0.9547 | 0.9972 | 4250 |
| L5_k4_baseline_s407 | 0.9570 | 0.9965 | 6000 |
| L5_k4_baseline_s408 | 0.9567 | 1.0000 | 3500 |
| L5_k4_baseline_s409 | 0.9420 | 0.9912 | 5250 |
| L5_k4_baseline_s410 | 0.9555 | 0.9942 | 4750 |
| L5_k4_baseline_s411 | 0.9607 | 0.9965 | 3250 |
| L5_k4_baseline_s412 | 0.9872 | 1.0000 | 2000 |
| L5_k4_baseline_s413 | 0.9460 | 0.9965 | 3500 |
| L5_k4_baseline_s414 | 0.9613 | 0.9948 | 3500 |
| L5_k4_baseline_s415 | 0.9790 | 1.0000 | 2250 |
| L5_k4_baseline_s416 | 0.9420 | 0.9840 | 4250 |
| L5_k4_baseline_s417 | 0.9537 | 0.9998 | 4500 |
| L5_k4_baseline_s418 | 0.9467 | 0.9908 | 5000 |
| L5_k4_baseline_s419 | 0.9605 | 0.9955 | 5000 |
| L6_k2_baseline_s400 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s401 | 0.9980 | 1.0000 | 500 |
| L6_k2_baseline_s402 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s403 | 0.9840 | 1.0000 | 500 |
| L6_k2_baseline_s404 | 0.9998 | 1.0000 | 500 |
| L6_k2_baseline_s405 | 0.9995 | 1.0000 | 500 |
| L6_k2_baseline_s406 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s407 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s408 | 0.9990 | 1.0000 | 500 |
| L6_k2_baseline_s409 | 1.0000 | 1.0000 | 750 |
| L6_k2_baseline_s410 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s411 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s412 | 0.9995 | 1.0000 | 500 |
| L6_k2_baseline_s413 | 0.9988 | 1.0000 | 500 |
| L6_k2_baseline_s414 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s415 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s416 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s417 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s418 | 0.9990 | 1.0000 | 500 |
| L6_k2_baseline_s419 | 1.0000 | 1.0000 | 500 |
| L6_k3_baseline_s400 | 0.9942 | 1.0000 | 1000 |
| L6_k3_baseline_s401 | 0.9965 | 1.0000 | 1000 |
| L6_k3_baseline_s402 | 0.9998 | 1.0000 | 1250 |
| L6_k3_baseline_s403 | 0.9910 | 1.0000 | 1250 |
| L6_k3_baseline_s404 | 0.9942 | 1.0000 | 1000 |
| L6_k3_baseline_s405 | 0.9995 | 1.0000 | 1000 |
| L6_k3_baseline_s406 | 0.9908 | 1.0000 | 1000 |
| L6_k3_baseline_s407 | 0.9985 | 1.0000 | 1000 |
| L6_k3_baseline_s408 | 0.9810 | 1.0000 | 1500 |
| L6_k3_baseline_s409 | 0.9862 | 1.0000 | 1000 |
| L6_k3_baseline_s410 | 0.9982 | 1.0000 | 1250 |
| L6_k3_baseline_s411 | 0.9980 | 1.0000 | 1250 |
| L6_k3_baseline_s412 | 0.9808 | 1.0000 | 750 |
| L6_k3_baseline_s413 | 0.9570 | 1.0000 | 750 |
| L6_k3_baseline_s414 | 0.9798 | 1.0000 | 1000 |
| L6_k3_baseline_s415 | 0.9892 | 1.0000 | 1250 |
| L6_k3_baseline_s416 | 0.9940 | 1.0000 | 1250 |
| L6_k3_baseline_s417 | 1.0000 | 1.0000 | 1000 |
| L6_k3_baseline_s418 | 0.9995 | 1.0000 | 1500 |
| L6_k3_baseline_s419 | 0.9762 | 1.0000 | 1000 |
| L6_k4_baseline_s400 | 0.9425 | 0.9950 | 5250 |
| L6_k4_baseline_s401 | 0.9962 | 1.0000 | 1250 |
| L6_k4_baseline_s402 | 0.9882 | 1.0000 | 3250 |
| L6_k4_baseline_s403 | 0.9825 | 1.0000 | 2250 |
| L6_k4_baseline_s404 | 0.9367 | 1.0000 | 4250 |
| L6_k4_baseline_s405 | 0.9995 | 1.0000 | 1500 |
| L6_k4_baseline_s406 | 0.9918 | 1.0000 | 2000 |
| L6_k4_baseline_s407 | 0.9845 | 1.0000 | 1750 |
| L6_k4_baseline_s408 | 0.9640 | 1.0000 | 1750 |
| L6_k4_baseline_s409 | 0.9770 | 1.0000 | 2000 |
| L6_k4_baseline_s410 | 0.9688 | 0.9998 | 3750 |
| L6_k4_baseline_s411 | 0.9617 | 0.9998 | 2750 |
| L6_k4_baseline_s412 | 0.9755 | 1.0000 | 2000 |
| L6_k4_baseline_s413 | 0.9980 | 1.0000 | 2000 |
| L6_k4_baseline_s414 | 0.9597 | 1.0000 | 2250 |
| L6_k4_baseline_s415 | 0.9597 | 1.0000 | 2000 |
| L6_k4_baseline_s416 | 0.9425 | 0.9982 | 3250 |
| L6_k4_baseline_s417 | 0.9795 | 1.0000 | 1500 |
| L6_k4_baseline_s418 | 0.9725 | 1.0000 | 2000 |
| L6_k4_baseline_s419 | 0.9885 | 1.0000 | 2750 |
