# R4 analysis (auto-generated)

Runs: {'baseline': 72, 'latent': 72}, seeds 200–205

## Verdict (H4: fully trained baselines, multi-step cells)

**not evaluable** — A1 not evaluable, KA not evaluable

```
{
 "primary": {
  "n_P": 12,
  "n_P_cells": 2,
  "n_N": 23,
  "n_B": 34,
  "zone_P_cells": [
   "L4k2",
   "L6k2"
  ],
  "N_used": {
   "n": 23,
   "hits": 7,
   "frac": 0.30434782608695654,
   "wilson95": [
    0.15603828020972454,
    0.5086612906057261
   ]
  },
  "N_bypassed": {
   "n": 23,
   "hits": 16,
   "frac": 0.6956521739130435,
   "wilson95": [
    0.49133870939427393,
    0.8439617197902755
   ]
  },
  "B_used": {
   "n": 34,
   "hits": 22,
   "frac": 0.6470588235294118,
   "wilson95": [
    0.4791365883001342,
    0.7851228510470394
   ]
  },
  "B_bypassed": {
   "n": 34,
   "hits": 11,
   "frac": 0.3235294117647059,
   "wilson95": [
    0.19131451326458573,
    0.4915741595188061
   ]
  },
  "A1": "not evaluable",
  "KA": "not evaluable",
  "verdict": "not evaluable"
 },
 "zone_P_cluster_bootstrap_descriptive": {
  "share_used": 0.08333333333333333,
  "share_used_ci95": [
   0.0,
   0.16666666666666666
  ],
  "share_bypassed": 0.9166666666666666,
  "share_bypassed_ci95": [
   0.8333333333333334,
   1.0
  ],
  "n_cells": 2,
  "per_cell": {
   "L4k2": {
    "used": "1/6",
    "bypassed": "5/6",
    "b": 0.9999166666666667
   },
   "L6k2": {
    "used": "0/6",
    "bypassed": "6/6",
    "b": 1.0
   }
  }
 },
 "secondary": {
  "S1": {
   "status": "not evaluable",
   "n_cells": 0
  },
  "S2": {
   "outcome": "no detectable change",
   "mcnemar_exact_p_two_sided": 1.0,
   "used_both": 30,
   "used_to_not": 0,
   "not_to_used": 0,
   "not_both": 39,
   "n": 69,
   "by_zone": {
    "B": {
     "used_both": 22,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 12,
     "n": 34
    },
    "N": {
     "used_both": 7,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 16,
     "n": 23
    },
    "P": {
     "used_both": 1,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 11,
     "n": 12
    }
   },
   "by_cell": {
    "L2k2": {
     "used_both": 6,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 0,
     "n": 6
    },
    "L3k2": {
     "used_both": 2,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 4,
     "n": 6
    },
    "L3k3": {
     "used_both": 5,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 1,
     "n": 6
    },
    "L4k2": {
     "used_both": 1,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 5,
     "n": 6
    },
    "L4k3": {
     "used_both": 2,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 4,
     "n": 6
    },
    "L4k4": {
     "used_both": 5,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 1,
     "n": 6
    },
    "L5k2": {
     "used_both": 0,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 6,
     "n": 6
    },
    "L5k3": {
     "used_both": 3,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 2,
     "n": 5
    },
    "L5k4": {
     "used_both": 4,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 1,
     "n": 5
    },
    "L6k2": {
     "used_both": 0,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 6,
     "n": 6
    },
    "L6k3": {
     "used_both": 2,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 4,
     "n": 6
    },
    "L6k4": {
     "used_both": 0,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 5,
     "n": 5
    }
   }
  },
  "S3": {
   "status": "fails",
   "pearson_r": 0.29762810400014467,
   "n_cells": 8,
   "cells": [
    {
     "L": 3,
     "kstar": 2,
     "r4_snapshot": 0.3333,
     "r3": 0.1
    },
    {
     "L": 4,
     "kstar": 2,
     "r4_snapshot": 0.1667,
     "r3": 0.2
    },
    {
     "L": 4,
     "kstar": 3,
     "r4_snapshot": 0.3333,
     "r3": 0.25
    },
    {
     "L": 5,
     "kstar": 2,
     "r4_snapshot": 0.0,
     "r3": 0.05
    },
    {
     "L": 5,
     "kstar": 3,
     "r4_snapshot": 0.6,
     "r3": 0.55
    },
    {
     "L": 6,
     "kstar": 2,
     "r4_snapshot": 0.0,
     "r3": 0.2
    },
    {
     "L": 6,
     "kstar": 3,
     "r4_snapshot": 0.3333,
     "r3": 0.3684
    },
    {
     "L": 6,
     "kstar": 4,
     "r4_snapshot": 0.0,
     "r3": 0.6
    }
   ]
  },
  "S4": {
   "status": "holds",
   "spearman_rho": -0.2771572273385455,
   "p_one_sided": 0.031107827687975653,
   "n_runs": 46,
   "mixed_cells": [
    "L3k2",
    "L3k3",
    "L4k2",
    "L4k3",
    "L4k4",
    "L5k3",
    "L5k4",
    "L6k3"
   ],
   "mean_steps_c_users": -62.5,
   "mean_steps_c_nonusers": 113.63636363636364
  }
 }
}
```

## Robustness and the old protocol

```
{
 "robustness": {
  "zones_from_cell_median": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 24,
   "n_P_cells": 4,
   "n_N": 11,
   "n_B": 34,
   "zone_P_cells": [
    "L3k2",
    "L4k2",
    "L5k2",
    "L6k2"
   ]
  },
  "zone_P_at_0.998": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 18,
   "n_P_cells": 3,
   "n_N": 17,
   "n_B": 34,
   "zone_P_cells": [
    "L4k2",
    "L5k2",
    "L6k2"
   ]
  },
  "zone_P_at_0.9995": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 12,
   "n_P_cells": 2,
   "n_N": 23,
   "n_B": 34,
   "zone_P_cells": [
    "L4k2",
    "L6k2"
   ]
  },
  "thought_use_at_snapshot_new_yardstick": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 12,
   "n_P_cells": 2,
   "n_N": 23,
   "n_B": 34,
   "zone_P_cells": [
    "L4k2",
    "L6k2"
   ]
  }
 },
 "old_protocol_for_comparison": {
  "verdict": "not evaluable",
  "A1": "not evaluable",
  "KA": "not evaluable",
  "n_P": 12,
  "n_P_cells": 2,
  "n_N": 23,
  "n_B": 34,
  "zone_P_cells": [
   "L4k2",
   "L6k2"
  ]
 }
}
```

## Cells

| cell | b_mean | b_median | b_min | b_snap_mean | zone | n_conv | used | bypassed | n_conv_snap | used_snap | bypassed_snap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2k2 | 0.9647 | 0.9656 | 0.9515 | 0.9647 | B | 6 | 6 | 0 | 6 | 6 | 0 |
| L3k2 | 0.9978 | 1.0000 | 0.9870 | 0.9978 | N | 6 | 2 | 4 | 6 | 2 | 4 |
| L3k3 | 0.9511 | 0.9481 | 0.9443 | 0.9511 | B | 6 | 5 | 1 | 6 | 5 | 1 |
| L4k2 | 0.9999 | 1.0000 | 0.9995 | 0.9999 | P | 6 | 1 | 5 | 6 | 1 | 5 |
| L4k3 | 0.9871 | 0.9896 | 0.9647 | 0.9871 | B | 6 | 2 | 4 | 6 | 2 | 4 |
| L4k4 | 0.9512 | 0.9519 | 0.9413 | 0.9512 | B | 6 | 5 | 1 | 6 | 5 | 1 |
| L5k2 | 0.9986 | 0.9994 | 0.9952 | 0.9986 | N | 6 | 0 | 6 | 6 | 0 | 6 |
| L5k3 | 0.9913 | 0.9981 | 0.9580 | 0.9913 | N | 5 | 3 | 2 | 5 | 3 | 2 |
| L5k4 | 0.9641 | 0.9532 | 0.9385 | 0.9641 | B | 5 | 4 | 1 | 5 | 4 | 1 |
| L6k2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | P | 6 | 0 | 6 | 6 | 0 | 6 |
| L6k3 | 0.9928 | 0.9948 | 0.9862 | 0.9928 | N | 6 | 2 | 4 | 6 | 2 | 4 |
| L6k4 | 0.9798 | 0.9871 | 0.9477 | 0.9798 | B | 5 | 0 | 4 | 5 | 0 | 4 |

## Descriptive

```
{
 "baseline_gain_from_extra_training": {
  "mean": 0.0,
  "min": 0.0,
  "n_final_below_snapshot": 0,
  "n_below_0.999_snapshot": 47,
  "n_below_0.999_final": 47,
  "lowest_final": [
   {
    "name": "L5_k4_baseline_s203",
    "snap_acc": 0.9385,
    "acc": 0.9385
   },
   {
    "name": "L4_k4_baseline_s200",
    "snap_acc": 0.94125,
    "acc": 0.94125
   },
   {
    "name": "L4_k4_baseline_s203",
    "snap_acc": 0.94275,
    "acc": 0.94275
   },
   {
    "name": "L3_k3_baseline_s204",
    "snap_acc": 0.94425,
    "acc": 0.94425
   },
   {
    "name": "L3_k3_baseline_s200",
    "snap_acc": 0.94575,
    "acc": 0.94575
   }
  ]
 },
 "latent_converged_by_L": {
  "2": {
   "final": "6/6",
   "snapshot": "6/6"
  },
  "3": {
   "final": "12/12",
   "snapshot": "12/12"
  },
  "4": {
   "final": "18/18",
   "snapshot": "18/18"
  },
  "5": {
   "final": "16/18",
   "snapshot": "16/18"
  },
  "6": {
   "final": "17/18",
   "snapshot": "17/18"
  }
 },
 "non_converged_latent_final": [
  {
   "name": "L5_k3_latent_s200",
   "acc": 0.9435,
   "snap_acc": 0.9435
  },
  {
   "name": "L5_k4_latent_s201",
   "acc": 0.9495,
   "snap_acc": 0.9495
  },
  {
   "name": "L6_k4_latent_s201",
   "acc": 0.949,
   "snap_acc": 0.949
  }
 ],
 "identity_patch_maxdiff_max": 0.0,
 "zone_P_users": [
  {
   "name": "L4_k2_latent_s202",
   "b": 0.9999166666666667,
   "acc": 0.99975,
   "isr": 0.794,
   "snap_isr_max": 0.794
  }
 ],
 "twin_descriptive": {
  "n_runs": 46,
  "spearman_rho": 0.046451973233430637,
  "p_two_sided": 0.759187660869017
 }
}
```


## All latent runs

| name | snap_acc | acc | converged | curriculum_steps | snap_isr_max | isr_max |
|---|---|---|---|---|---|---|
| L2_k2_latent_s200 | 1.0000 | 1.0000 | True | 1250 | 0.939 | 0.939 |
| L2_k2_latent_s201 | 1.0000 | 1.0000 | True | 750 | 0.758 | 0.758 |
| L2_k2_latent_s202 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s203 | 0.9980 | 0.9980 | True | 1000 | 1.000 | 1.000 |
| L2_k2_latent_s204 | 1.0000 | 1.0000 | True | 1250 | 1.000 | 1.000 |
| L2_k2_latent_s205 | 0.9982 | 0.9982 | True | 750 | 0.928 | 0.928 |
| L3_k2_latent_s200 | 0.9912 | 0.9912 | True | 500 | 0.004 | 0.004 |
| L3_k2_latent_s201 | 1.0000 | 1.0000 | True | 500 | 1.000 | 1.000 |
| L3_k2_latent_s202 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s203 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s204 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s205 | 1.0000 | 1.0000 | True | 750 | 0.971 | 0.971 |
| L3_k3_latent_s200 | 0.9998 | 0.9998 | True | 1000 | 0.971 | 0.971 |
| L3_k3_latent_s201 | 0.9990 | 0.9990 | True | 750 | 0.999 | 0.999 |
| L3_k3_latent_s202 | 0.9610 | 0.9610 | True | 1750 | 0.013 | 0.013 |
| L3_k3_latent_s203 | 0.9945 | 0.9945 | True | 1000 | 0.850 | 0.850 |
| L3_k3_latent_s204 | 0.9935 | 0.9935 | True | 750 | 0.991 | 0.991 |
| L3_k3_latent_s205 | 1.0000 | 1.0000 | True | 1500 | 0.999 | 0.999 |
| L4_k2_latent_s200 | 0.9848 | 0.9848 | True | 500 | 0.006 | 0.006 |
| L4_k2_latent_s201 | 0.9972 | 0.9972 | True | 750 | 0.002 | 0.002 |
| L4_k2_latent_s202 | 0.9998 | 0.9998 | True | 750 | 0.794 | 0.794 |
| L4_k2_latent_s203 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s204 | 0.9928 | 0.9928 | True | 500 | 0.002 | 0.002 |
| L4_k2_latent_s205 | 0.9995 | 0.9995 | True | 500 | 0.001 | 0.001 |
| L4_k3_latent_s200 | 0.9940 | 0.9940 | True | 750 | 0.003 | 0.003 |
| L4_k3_latent_s201 | 1.0000 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s202 | 0.9990 | 0.9990 | True | 1000 | 0.992 | 0.992 |
| L4_k3_latent_s203 | 0.9960 | 0.9960 | True | 1000 | 0.003 | 0.003 |
| L4_k3_latent_s204 | 1.0000 | 1.0000 | True | 1250 | 0.001 | 0.001 |
| L4_k3_latent_s205 | 1.0000 | 1.0000 | True | 1250 | 0.999 | 0.999 |
| L4_k4_latent_s200 | 0.9908 | 0.9908 | True | 1500 | 0.989 | 0.989 |
| L4_k4_latent_s201 | 0.9515 | 0.9515 | True | 3000 | 0.025 | 0.025 |
| L4_k4_latent_s202 | 0.9732 | 0.9732 | True | 1500 | 0.941 | 0.941 |
| L4_k4_latent_s203 | 0.9932 | 0.9932 | True | 1500 | 0.983 | 0.983 |
| L4_k4_latent_s204 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L4_k4_latent_s205 | 0.9998 | 0.9998 | True | 1500 | 1.000 | 1.000 |
| L5_k2_latent_s200 | 0.9978 | 0.9978 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s201 | 0.9992 | 0.9992 | True | 500 | 0.000 | 0.000 |
| L5_k2_latent_s202 | 0.9865 | 0.9865 | True | 500 | 0.004 | 0.004 |
| L5_k2_latent_s203 | 0.9968 | 0.9968 | True | 750 | 0.001 | 0.001 |
| L5_k2_latent_s204 | 0.9758 | 0.9758 | True | 500 | 0.265 | 0.265 |
| L5_k2_latent_s205 | 0.9948 | 0.9948 | True | 500 | 0.003 | 0.003 |
| L5_k3_latent_s200 | 0.9435 | 0.9435 | False | 1000 | 0.025 | 0.025 |
| L5_k3_latent_s201 | 0.9965 | 0.9965 | True | 750 | 0.997 | 0.997 |
| L5_k3_latent_s202 | 0.9985 | 0.9985 | True | 750 | 0.002 | 0.002 |
| L5_k3_latent_s203 | 0.9910 | 0.9910 | True | 1000 | 0.005 | 0.005 |
| L5_k3_latent_s204 | 0.9978 | 0.9978 | True | 1000 | 0.833 | 0.833 |
| L5_k3_latent_s205 | 0.9885 | 0.9885 | True | 1000 | 0.989 | 0.989 |
| L5_k4_latent_s200 | 0.9988 | 0.9988 | True | 1250 | 0.999 | 0.999 |
| L5_k4_latent_s201 | 0.9495 | 0.9495 | False | 2000 | 0.064 | 0.064 |
| L5_k4_latent_s202 | 0.9995 | 0.9995 | True | 1500 | 0.982 | 0.982 |
| L5_k4_latent_s203 | 0.9615 | 0.9615 | True | 1250 | 0.944 | 0.944 |
| L5_k4_latent_s204 | 0.9892 | 0.9892 | True | 1500 | 0.988 | 0.988 |
| L5_k4_latent_s205 | 0.9718 | 0.9718 | True | 2000 | 0.015 | 0.015 |
| L6_k2_latent_s200 | 0.9788 | 0.9788 | True | 500 | 0.025 | 0.025 |
| L6_k2_latent_s201 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s202 | 0.9962 | 0.9962 | True | 500 | 0.001 | 0.001 |
| L6_k2_latent_s203 | 0.9962 | 0.9962 | True | 750 | 0.002 | 0.002 |
| L6_k2_latent_s204 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L6_k2_latent_s205 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k3_latent_s200 | 0.9962 | 0.9962 | True | 1250 | 0.003 | 0.003 |
| L6_k3_latent_s201 | 0.9975 | 0.9975 | True | 1250 | 0.003 | 0.003 |
| L6_k3_latent_s202 | 0.9958 | 0.9958 | True | 1250 | 0.211 | 0.211 |
| L6_k3_latent_s203 | 0.9802 | 0.9802 | True | 1000 | 0.792 | 0.792 |
| L6_k3_latent_s204 | 0.9968 | 0.9968 | True | 1250 | 0.217 | 0.217 |
| L6_k3_latent_s205 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s200 | 0.9715 | 0.9715 | True | 2000 | 0.037 | 0.037 |
| L6_k4_latent_s201 | 0.9490 | 0.9490 | False | 1750 | 0.021 | 0.021 |
| L6_k4_latent_s202 | 0.9782 | 0.9782 | True | 2250 | 0.009 | 0.009 |
| L6_k4_latent_s203 | 0.9630 | 0.9630 | True | 2250 | 0.636 | 0.636 |
| L6_k4_latent_s204 | 0.9868 | 0.9868 | True | 2750 | 0.005 | 0.005 |
| L6_k4_latent_s205 | 0.9725 | 0.9725 | True | 1750 | 0.070 | 0.070 |

## All baseline runs

| name | snap_acc | acc | curriculum_steps |
|---|---|---|---|
| L2_k2_baseline_s200 | 0.9740 | 0.9740 | 2000 |
| L2_k2_baseline_s201 | 0.9683 | 0.9683 | 4500 |
| L2_k2_baseline_s202 | 0.9720 | 0.9720 | 2250 |
| L2_k2_baseline_s203 | 0.9597 | 0.9597 | 2750 |
| L2_k2_baseline_s204 | 0.9515 | 0.9515 | 2750 |
| L2_k2_baseline_s205 | 0.9630 | 0.9630 | 1750 |
| L3_k2_baseline_s200 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s201 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s202 | 0.9870 | 0.9870 | 500 |
| L3_k2_baseline_s203 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s204 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s205 | 1.0000 | 1.0000 | 750 |
| L3_k3_baseline_s200 | 0.9457 | 0.9457 | 2750 |
| L3_k3_baseline_s201 | 0.9530 | 0.9530 | 2750 |
| L3_k3_baseline_s202 | 0.9483 | 0.9483 | 3000 |
| L3_k3_baseline_s203 | 0.9673 | 0.9673 | 2250 |
| L3_k3_baseline_s204 | 0.9443 | 0.9443 | 3750 |
| L3_k3_baseline_s205 | 0.9480 | 0.9480 | 2000 |
| L4_k2_baseline_s200 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s201 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s202 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s203 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s204 | 0.9995 | 0.9995 | 500 |
| L4_k2_baseline_s205 | 1.0000 | 1.0000 | 500 |
| L4_k3_baseline_s200 | 0.9905 | 0.9905 | 1500 |
| L4_k3_baseline_s201 | 0.9647 | 0.9647 | 1500 |
| L4_k3_baseline_s202 | 0.9955 | 0.9955 | 750 |
| L4_k3_baseline_s203 | 0.9835 | 0.9835 | 1000 |
| L4_k3_baseline_s204 | 0.9888 | 0.9888 | 1000 |
| L4_k3_baseline_s205 | 0.9998 | 0.9998 | 1000 |
| L4_k4_baseline_s200 | 0.9413 | 0.9413 | 3500 |
| L4_k4_baseline_s201 | 0.9615 | 0.9615 | 3750 |
| L4_k4_baseline_s202 | 0.9563 | 0.9563 | 2500 |
| L4_k4_baseline_s203 | 0.9427 | 0.9427 | 3750 |
| L4_k4_baseline_s204 | 0.9475 | 0.9475 | 3500 |
| L4_k4_baseline_s205 | 0.9580 | 0.9580 | 3000 |
| L5_k2_baseline_s200 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s201 | 0.9998 | 0.9998 | 500 |
| L5_k2_baseline_s202 | 0.9990 | 0.9990 | 500 |
| L5_k2_baseline_s203 | 0.9975 | 0.9975 | 750 |
| L5_k2_baseline_s204 | 0.9952 | 0.9952 | 500 |
| L5_k2_baseline_s205 | 1.0000 | 1.0000 | 500 |
| L5_k3_baseline_s200 | 0.9990 | 0.9990 | 1250 |
| L5_k3_baseline_s201 | 0.9580 | 0.9580 | 1000 |
| L5_k3_baseline_s202 | 0.9972 | 0.9972 | 1000 |
| L5_k3_baseline_s203 | 0.9998 | 0.9998 | 1000 |
| L5_k3_baseline_s204 | 0.9940 | 0.9940 | 1250 |
| L5_k3_baseline_s205 | 0.9998 | 0.9998 | 1000 |
| L5_k4_baseline_s200 | 0.9550 | 0.9550 | 3750 |
| L5_k4_baseline_s201 | 0.9475 | 0.9475 | 4500 |
| L5_k4_baseline_s202 | 0.9980 | 0.9980 | 1500 |
| L5_k4_baseline_s203 | 0.9385 | 0.9385 | 4500 |
| L5_k4_baseline_s204 | 0.9942 | 0.9942 | 1750 |
| L5_k4_baseline_s205 | 0.9515 | 0.9515 | 3500 |
| L6_k2_baseline_s200 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s201 | 1.0000 | 1.0000 | 750 |
| L6_k2_baseline_s202 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s203 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s204 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s205 | 1.0000 | 1.0000 | 500 |
| L6_k3_baseline_s200 | 0.9868 | 0.9868 | 1000 |
| L6_k3_baseline_s201 | 0.9942 | 0.9942 | 1250 |
| L6_k3_baseline_s202 | 0.9982 | 0.9982 | 1500 |
| L6_k3_baseline_s203 | 0.9952 | 0.9952 | 1250 |
| L6_k3_baseline_s204 | 0.9962 | 0.9962 | 1000 |
| L6_k3_baseline_s205 | 0.9862 | 0.9862 | 1250 |
| L6_k4_baseline_s200 | 0.9477 | 0.9477 | 3500 |
| L6_k4_baseline_s201 | 0.9653 | 0.9653 | 1750 |
| L6_k4_baseline_s202 | 0.9980 | 0.9980 | 1750 |
| L6_k4_baseline_s203 | 0.9852 | 0.9852 | 1500 |
| L6_k4_baseline_s204 | 0.9890 | 0.9890 | 2000 |
| L6_k4_baseline_s205 | 0.9935 | 0.9935 | 1500 |
