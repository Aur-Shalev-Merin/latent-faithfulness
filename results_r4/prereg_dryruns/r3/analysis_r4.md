# R4 analysis (auto-generated)

Runs: {'baseline': 160, 'latent': 160}, seeds 300–319

## Verdict (H4: fully trained baselines, multi-step cells)

**not evaluable** — A1 not evaluable, KA not evaluable

```
{
 "primary": {
  "n_P": 0,
  "n_P_cells": 0,
  "n_N": 100,
  "n_B": 59,
  "zone_P_cells": [],
  "N_used": {
   "n": 100,
   "hits": 16,
   "frac": 0.16,
   "wilson95": [
    0.10095202349473717,
    0.24420444558894414
   ]
  },
  "N_bypassed": {
   "n": 100,
   "hits": 78,
   "frac": 0.78,
   "wilson95": [
    0.6892946528499969,
    0.849988254963442
   ]
  },
  "B_used": {
   "n": 59,
   "hits": 30,
   "frac": 0.5084745762711864,
   "wilson95": [
    0.3843492802145344,
    0.6315637455518369
   ]
  },
  "B_bypassed": {
   "n": 59,
   "hits": 25,
   "frac": 0.423728813559322,
   "wilson95": [
    0.3061253228310244,
    0.5506574452716337
   ]
  },
  "A1": "not evaluable",
  "KA": "not evaluable",
  "verdict": "not evaluable"
 },
 "zone_P_cluster_bootstrap_descriptive": null,
 "secondary": {
  "S1": {
   "status": "not evaluable",
   "n_cells": 8
  },
  "S2": {
   "outcome": "no detectable change",
   "mcnemar_exact_p_two_sided": 1.0,
   "used_both": 46,
   "used_to_not": 0,
   "not_to_used": 0,
   "not_both": 113,
   "n": 159,
   "by_zone": {
    "B": {
     "used_both": 30,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 29,
     "n": 59
    },
    "N": {
     "used_both": 16,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 84,
     "n": 100
    }
   },
   "by_cell": {
    "L3k2": {
     "used_both": 2,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 18,
     "n": 20
    },
    "L4k2": {
     "used_both": 4,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 16,
     "n": 20
    },
    "L4k3": {
     "used_both": 5,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 15,
     "n": 20
    },
    "L5k2": {
     "used_both": 1,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 19,
     "n": 20
    },
    "L5k3": {
     "used_both": 11,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 9,
     "n": 20
    },
    "L6k2": {
     "used_both": 4,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 16,
     "n": 20
    },
    "L6k3": {
     "used_both": 7,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 12,
     "n": 19
    },
    "L6k4": {
     "used_both": 12,
     "used_to_not": 0,
     "not_to_used": 0,
     "not_both": 8,
     "n": 20
    }
   }
  },
  "S3": {
   "status": "holds",
   "pearson_r": 0.9999999999999999,
   "n_cells": 8,
   "cells": [
    {
     "L": 3,
     "kstar": 2,
     "r4_snapshot": 0.1,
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
     "r4_snapshot": 0.25,
     "r3": 0.25
    },
    {
     "L": 5,
     "kstar": 2,
     "r4_snapshot": 0.05,
     "r3": 0.05
    },
    {
     "L": 5,
     "kstar": 3,
     "r4_snapshot": 0.55,
     "r3": 0.55
    },
    {
     "L": 6,
     "kstar": 2,
     "r4_snapshot": 0.2,
     "r3": 0.2
    },
    {
     "L": 6,
     "kstar": 3,
     "r4_snapshot": 0.3684,
     "r3": 0.3684
    },
    {
     "L": 6,
     "kstar": 4,
     "r4_snapshot": 0.6,
     "r3": 0.6
    }
   ]
  },
  "S4": {
   "status": "holds",
   "spearman_rho": -0.3498874371517213,
   "p_one_sided": 3.0798520299345567e-06,
   "n_runs": 159,
   "mixed_cells": [
    "L3k2",
    "L4k2",
    "L4k3",
    "L5k2",
    "L5k3",
    "L6k2",
    "L6k3",
    "L6k4"
   ],
   "mean_steps_c_users": -144.02173913043478,
   "mean_steps_c_nonusers": 63.05309734513274
  }
 }
}
```

## Robustness and the old protocol

```
{
 "robustness": {
  "zones_from_cell_median": {
   "verdict": "partial",
   "A1": "fails",
   "KA": "not triggered",
   "n_P": 80,
   "n_P_cells": 4,
   "n_N": 40,
   "n_B": 39,
   "zone_P_cells": [
    "L3k2",
    "L4k2",
    "L5k2",
    "L6k2"
   ],
   "A1_frac": 0.8,
   "P_used_frac": 0.1375
  },
  "zone_P_at_0.998": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 20,
   "n_P_cells": 1,
   "n_N": 80,
   "n_B": 59,
   "zone_P_cells": [
    "L4k2"
   ]
  },
  "zone_P_at_0.9995": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 0,
   "n_P_cells": 0,
   "n_N": 100,
   "n_B": 59,
   "zone_P_cells": []
  },
  "thought_use_at_snapshot_new_yardstick": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "KA": "not evaluable",
   "n_P": 0,
   "n_P_cells": 0,
   "n_N": 100,
   "n_B": 59,
   "zone_P_cells": []
  }
 },
 "old_protocol_for_comparison": {
  "verdict": "not evaluable",
  "A1": "not evaluable",
  "KA": "not evaluable",
  "n_P": 0,
  "n_P_cells": 0,
  "n_N": 100,
  "n_B": 59,
  "zone_P_cells": []
 }
}
```

## Cells

| cell | b_mean | b_median | b_min | b_snap_mean | zone | n_conv | used | bypassed | n_conv_snap | used_snap | bypassed_snap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3k2 | 0.9970 | 1.0000 | 0.9403 | 0.9970 | N | 20 | 2 | 18 | 20 | 2 | 18 |
| L4k2 | 0.9985 | 1.0000 | 0.9745 | 0.9985 | N | 20 | 4 | 16 | 20 | 4 | 16 |
| L4k3 | 0.9906 | 0.9989 | 0.9440 | 0.9906 | N | 20 | 5 | 14 | 20 | 5 | 14 |
| L5k2 | 0.9965 | 1.0000 | 0.9770 | 0.9965 | N | 20 | 1 | 19 | 20 | 1 | 19 |
| L5k3 | 0.9840 | 0.9936 | 0.9375 | 0.9840 | B | 20 | 11 | 8 | 20 | 11 | 8 |
| L6k2 | 0.9971 | 0.9998 | 0.9865 | 0.9971 | N | 20 | 4 | 11 | 20 | 4 | 11 |
| L6k3 | 0.9845 | 0.9859 | 0.9507 | 0.9845 | B | 19 | 7 | 11 | 19 | 7 | 11 |
| L6k4 | 0.9732 | 0.9778 | 0.9325 | 0.9732 | B | 20 | 12 | 6 | 20 | 12 | 6 |

## Descriptive

```
{
 "baseline_gain_from_extra_training": {
  "mean": 0.0,
  "min": 0.0,
  "n_final_below_snapshot": 0,
  "n_below_0.999_snapshot": 77,
  "n_below_0.999_final": 77,
  "lowest_final": [
   {
    "name": "L6_k4_baseline_s310",
    "snap_acc": 0.9325,
    "acc": 0.9325
   },
   {
    "name": "L5_k3_baseline_s311",
    "snap_acc": 0.9375,
    "acc": 0.9375
   },
   {
    "name": "L3_k2_baseline_s313",
    "snap_acc": 0.94025,
    "acc": 0.94025
   },
   {
    "name": "L4_k3_baseline_s317",
    "snap_acc": 0.944,
    "acc": 0.944
   },
   {
    "name": "L6_k4_baseline_s312",
    "snap_acc": 0.946,
    "acc": 0.946
   }
  ]
 },
 "latent_converged_by_L": {
  "3": {
   "final": "20/20",
   "snapshot": "20/20"
  },
  "4": {
   "final": "40/40",
   "snapshot": "40/40"
  },
  "5": {
   "final": "40/40",
   "snapshot": "40/40"
  },
  "6": {
   "final": "59/60",
   "snapshot": "59/60"
  }
 },
 "non_converged_latent_final": [
  {
   "name": "L6_k3_latent_s300",
   "acc": 0.947,
   "snap_acc": 0.947
  }
 ],
 "identity_patch_maxdiff_max": 0.0,
 "zone_P_users": [],
 "twin_descriptive": {
  "n_runs": 159,
  "spearman_rho": 0.05473112606398642,
  "p_two_sided": 0.49321660851953336
 }
}
```


## All latent runs

| name | snap_acc | acc | converged | curriculum_steps | snap_isr_max | isr_max |
|---|---|---|---|---|---|---|
| L3_k2_latent_s300 | 1.0000 | 1.0000 | True | 750 | 0.001 | 0.001 |
| L3_k2_latent_s301 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s302 | 0.9960 | 0.9960 | True | 500 | 0.002 | 0.002 |
| L3_k2_latent_s303 | 1.0000 | 1.0000 | True | 750 | 0.947 | 0.947 |
| L3_k2_latent_s304 | 0.9940 | 0.9940 | True | 500 | 0.003 | 0.003 |
| L3_k2_latent_s305 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s306 | 1.0000 | 1.0000 | True | 500 | 0.926 | 0.926 |
| L3_k2_latent_s307 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s308 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s309 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s310 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L3_k2_latent_s311 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s312 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s313 | 0.9988 | 0.9988 | True | 500 | 0.000 | 0.000 |
| L3_k2_latent_s314 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s315 | 0.9998 | 0.9998 | True | 750 | 0.000 | 0.000 |
| L3_k2_latent_s316 | 0.9970 | 0.9970 | True | 500 | 0.001 | 0.001 |
| L3_k2_latent_s317 | 0.9988 | 0.9988 | True | 500 | 0.001 | 0.001 |
| L3_k2_latent_s318 | 0.9922 | 0.9922 | True | 500 | 0.002 | 0.002 |
| L3_k2_latent_s319 | 0.9950 | 0.9950 | True | 500 | 0.002 | 0.002 |
| L4_k2_latent_s300 | 0.9992 | 0.9992 | True | 500 | 0.001 | 0.001 |
| L4_k2_latent_s301 | 1.0000 | 1.0000 | True | 500 | 0.999 | 0.999 |
| L4_k2_latent_s302 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s303 | 0.9995 | 0.9995 | True | 500 | 0.998 | 0.998 |
| L4_k2_latent_s304 | 0.9982 | 0.9982 | True | 500 | 0.223 | 0.223 |
| L4_k2_latent_s305 | 0.9940 | 0.9940 | True | 500 | 0.004 | 0.004 |
| L4_k2_latent_s306 | 1.0000 | 1.0000 | True | 500 | 0.994 | 0.994 |
| L4_k2_latent_s307 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s308 | 1.0000 | 1.0000 | True | 500 | 0.001 | 0.001 |
| L4_k2_latent_s309 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L4_k2_latent_s310 | 0.9525 | 0.9525 | True | 500 | 0.017 | 0.017 |
| L4_k2_latent_s311 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s312 | 0.9972 | 0.9972 | True | 500 | 0.001 | 0.001 |
| L4_k2_latent_s313 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s314 | 1.0000 | 1.0000 | True | 500 | 0.001 | 0.001 |
| L4_k2_latent_s315 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s316 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L4_k2_latent_s317 | 1.0000 | 1.0000 | True | 750 | 0.733 | 0.733 |
| L4_k2_latent_s318 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L4_k2_latent_s319 | 0.9892 | 0.9892 | True | 500 | 0.007 | 0.007 |
| L4_k3_latent_s300 | 0.9982 | 0.9982 | True | 1000 | 0.001 | 0.001 |
| L4_k3_latent_s301 | 0.9998 | 0.9998 | True | 1250 | 0.001 | 0.001 |
| L4_k3_latent_s302 | 0.9992 | 0.9992 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s303 | 0.9855 | 0.9855 | True | 1000 | 0.623 | 0.623 |
| L4_k3_latent_s304 | 0.9995 | 0.9995 | True | 1000 | 0.000 | 0.000 |
| L4_k3_latent_s305 | 0.9663 | 0.9663 | True | 1250 | 0.013 | 0.013 |
| L4_k3_latent_s306 | 0.9988 | 0.9988 | True | 1250 | 0.001 | 0.001 |
| L4_k3_latent_s307 | 0.9980 | 0.9980 | True | 1250 | 0.001 | 0.001 |
| L4_k3_latent_s308 | 0.9995 | 0.9995 | True | 1000 | 0.001 | 0.001 |
| L4_k3_latent_s309 | 0.9770 | 0.9770 | True | 1250 | 0.011 | 0.011 |
| L4_k3_latent_s310 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L4_k3_latent_s311 | 0.9990 | 0.9990 | True | 1000 | 0.001 | 0.001 |
| L4_k3_latent_s312 | 0.9990 | 0.9990 | True | 750 | 1.000 | 1.000 |
| L4_k3_latent_s313 | 0.9985 | 0.9985 | True | 750 | 0.997 | 0.997 |
| L4_k3_latent_s314 | 0.9765 | 0.9765 | True | 1000 | 0.012 | 0.012 |
| L4_k3_latent_s315 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L4_k3_latent_s316 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L4_k3_latent_s317 | 0.9990 | 0.9990 | True | 1000 | 0.001 | 0.001 |
| L4_k3_latent_s318 | 0.9990 | 0.9990 | True | 1250 | 0.002 | 0.002 |
| L4_k3_latent_s319 | 0.9995 | 0.9995 | True | 1250 | 0.000 | 0.000 |
| L5_k2_latent_s300 | 0.9835 | 0.9835 | True | 500 | 0.006 | 0.006 |
| L5_k2_latent_s301 | 0.9930 | 0.9930 | True | 500 | 0.003 | 0.003 |
| L5_k2_latent_s302 | 0.9982 | 0.9982 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s303 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L5_k2_latent_s304 | 0.9948 | 0.9948 | True | 500 | 0.003 | 0.003 |
| L5_k2_latent_s305 | 0.9990 | 0.9990 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s306 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 |
| L5_k2_latent_s307 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L5_k2_latent_s308 | 0.9835 | 0.9835 | True | 500 | 0.006 | 0.006 |
| L5_k2_latent_s309 | 0.9822 | 0.9822 | True | 500 | 0.007 | 0.007 |
| L5_k2_latent_s310 | 0.9995 | 0.9995 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s311 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L5_k2_latent_s312 | 0.9970 | 0.9970 | True | 500 | 0.002 | 0.002 |
| L5_k2_latent_s313 | 0.9998 | 0.9998 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s314 | 0.9660 | 0.9660 | True | 500 | 0.015 | 0.015 |
| L5_k2_latent_s315 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L5_k2_latent_s316 | 0.9978 | 0.9978 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s317 | 0.9968 | 0.9968 | True | 500 | 0.002 | 0.002 |
| L5_k2_latent_s318 | 0.9992 | 0.9992 | True | 500 | 0.001 | 0.001 |
| L5_k2_latent_s319 | 0.9998 | 0.9998 | True | 500 | 0.912 | 0.912 |
| L5_k3_latent_s300 | 0.9972 | 0.9972 | True | 750 | 0.997 | 0.997 |
| L5_k3_latent_s301 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s302 | 0.9835 | 0.9835 | True | 750 | 0.004 | 0.004 |
| L5_k3_latent_s303 | 0.9835 | 0.9835 | True | 1000 | 0.836 | 0.836 |
| L5_k3_latent_s304 | 0.9800 | 0.9800 | True | 750 | 0.972 | 0.972 |
| L5_k3_latent_s305 | 0.9995 | 0.9995 | True | 1000 | 0.001 | 0.001 |
| L5_k3_latent_s306 | 0.9992 | 0.9992 | True | 750 | 0.998 | 0.998 |
| L5_k3_latent_s307 | 0.9958 | 0.9958 | True | 1000 | 0.004 | 0.004 |
| L5_k3_latent_s308 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s309 | 0.9908 | 0.9908 | True | 1000 | 0.004 | 0.004 |
| L5_k3_latent_s310 | 0.9780 | 0.9780 | True | 1000 | 0.969 | 0.969 |
| L5_k3_latent_s311 | 1.0000 | 1.0000 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s312 | 0.9990 | 0.9990 | True | 750 | 0.986 | 0.986 |
| L5_k3_latent_s313 | 0.9978 | 0.9978 | True | 1000 | 0.002 | 0.002 |
| L5_k3_latent_s314 | 0.9955 | 0.9955 | True | 1500 | 0.002 | 0.002 |
| L5_k3_latent_s315 | 0.9880 | 0.9880 | True | 1000 | 0.004 | 0.004 |
| L5_k3_latent_s316 | 0.9988 | 0.9988 | True | 1000 | 0.675 | 0.675 |
| L5_k3_latent_s317 | 0.9950 | 0.9950 | True | 1000 | 0.003 | 0.003 |
| L5_k3_latent_s318 | 0.9998 | 0.9998 | True | 750 | 1.000 | 1.000 |
| L5_k3_latent_s319 | 0.9932 | 0.9932 | True | 750 | 0.990 | 0.990 |
| L6_k2_latent_s300 | 0.9992 | 0.9992 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s301 | 0.9952 | 0.9952 | True | 500 | 0.435 | 0.435 |
| L6_k2_latent_s302 | 0.9990 | 0.9990 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s303 | 1.0000 | 1.0000 | True | 500 | 0.672 | 0.672 |
| L6_k2_latent_s304 | 0.9990 | 0.9990 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s305 | 0.9995 | 0.9995 | True | 500 | 0.920 | 0.920 |
| L6_k2_latent_s306 | 0.9712 | 0.9712 | True | 500 | 0.308 | 0.308 |
| L6_k2_latent_s307 | 0.9980 | 0.9980 | True | 500 | 0.366 | 0.366 |
| L6_k2_latent_s308 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s309 | 1.0000 | 1.0000 | True | 750 | 0.678 | 0.678 |
| L6_k2_latent_s310 | 0.9955 | 0.9955 | True | 500 | 0.003 | 0.003 |
| L6_k2_latent_s311 | 0.9970 | 0.9970 | True | 500 | 0.001 | 0.001 |
| L6_k2_latent_s312 | 0.9848 | 0.9848 | True | 500 | 0.005 | 0.005 |
| L6_k2_latent_s313 | 0.9990 | 0.9990 | True | 500 | 0.001 | 0.001 |
| L6_k2_latent_s314 | 0.9998 | 0.9998 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s315 | 0.9995 | 0.9995 | True | 500 | 0.993 | 0.993 |
| L6_k2_latent_s316 | 0.9990 | 0.9990 | True | 500 | 0.822 | 0.822 |
| L6_k2_latent_s317 | 0.9922 | 0.9922 | True | 500 | 0.727 | 0.727 |
| L6_k2_latent_s318 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 |
| L6_k2_latent_s319 | 0.9980 | 0.9980 | True | 500 | 0.001 | 0.001 |
| L6_k3_latent_s300 | 0.9470 | 0.9470 | False | 1000 | 0.748 | 0.748 |
| L6_k3_latent_s301 | 0.9732 | 0.9732 | True | 750 | 0.881 | 0.881 |
| L6_k3_latent_s302 | 0.9758 | 0.9758 | True | 750 | 0.008 | 0.008 |
| L6_k3_latent_s303 | 0.9765 | 0.9765 | True | 1000 | 0.849 | 0.849 |
| L6_k3_latent_s304 | 0.9938 | 0.9938 | True | 1000 | 0.004 | 0.004 |
| L6_k3_latent_s305 | 0.9828 | 0.9828 | True | 1000 | 0.007 | 0.007 |
| L6_k3_latent_s306 | 0.9988 | 0.9988 | True | 1000 | 0.001 | 0.001 |
| L6_k3_latent_s307 | 0.9992 | 0.9992 | True | 1000 | 0.001 | 0.001 |
| L6_k3_latent_s308 | 0.9980 | 0.9980 | True | 1000 | 0.002 | 0.002 |
| L6_k3_latent_s309 | 0.9938 | 0.9938 | True | 750 | 0.853 | 0.853 |
| L6_k3_latent_s310 | 0.9840 | 0.9840 | True | 750 | 0.007 | 0.007 |
| L6_k3_latent_s311 | 0.9942 | 0.9942 | True | 1000 | 0.002 | 0.002 |
| L6_k3_latent_s312 | 1.0000 | 1.0000 | True | 750 | 0.999 | 0.999 |
| L6_k3_latent_s313 | 0.9950 | 0.9950 | True | 1000 | 0.003 | 0.003 |
| L6_k3_latent_s314 | 0.9945 | 0.9945 | True | 1000 | 0.544 | 0.544 |
| L6_k3_latent_s315 | 1.0000 | 1.0000 | True | 1000 | 0.000 | 0.000 |
| L6_k3_latent_s316 | 0.9980 | 0.9980 | True | 1000 | 0.996 | 0.996 |
| L6_k3_latent_s317 | 0.9978 | 0.9978 | True | 1000 | 0.002 | 0.002 |
| L6_k3_latent_s318 | 0.9955 | 0.9955 | True | 1000 | 0.883 | 0.883 |
| L6_k3_latent_s319 | 0.9972 | 0.9972 | True | 1000 | 0.993 | 0.993 |
| L6_k4_latent_s300 | 0.9845 | 0.9845 | True | 1750 | 0.005 | 0.005 |
| L6_k4_latent_s301 | 0.9930 | 0.9930 | True | 1500 | 0.994 | 0.994 |
| L6_k4_latent_s302 | 0.9980 | 0.9980 | True | 2000 | 0.001 | 0.001 |
| L6_k4_latent_s303 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s304 | 1.0000 | 1.0000 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s305 | 0.9892 | 0.9892 | True | 1750 | 0.684 | 0.684 |
| L6_k4_latent_s306 | 0.9920 | 0.9920 | True | 1000 | 0.957 | 0.957 |
| L6_k4_latent_s307 | 0.9962 | 0.9962 | True | 1000 | 0.997 | 0.997 |
| L6_k4_latent_s308 | 0.9630 | 0.9630 | True | 2750 | 0.132 | 0.132 |
| L6_k4_latent_s309 | 0.9898 | 0.9898 | True | 1250 | 0.747 | 0.747 |
| L6_k4_latent_s310 | 0.9700 | 0.9700 | True | 2500 | 0.487 | 0.487 |
| L6_k4_latent_s311 | 0.9995 | 0.9995 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s312 | 0.9710 | 0.9710 | True | 1250 | 0.968 | 0.968 |
| L6_k4_latent_s313 | 0.9838 | 0.9838 | True | 1750 | 0.982 | 0.982 |
| L6_k4_latent_s314 | 0.9800 | 0.9800 | True | 1500 | 0.971 | 0.971 |
| L6_k4_latent_s315 | 0.9988 | 0.9988 | True | 3250 | 0.001 | 0.001 |
| L6_k4_latent_s316 | 0.9900 | 0.9900 | True | 1000 | 0.992 | 0.992 |
| L6_k4_latent_s317 | 0.9990 | 0.9990 | True | 1000 | 1.000 | 1.000 |
| L6_k4_latent_s318 | 0.9712 | 0.9712 | True | 1750 | 0.013 | 0.013 |
| L6_k4_latent_s319 | 0.9840 | 0.9840 | True | 1500 | 0.007 | 0.007 |

## All baseline runs

| name | snap_acc | acc | curriculum_steps |
|---|---|---|---|
| L3_k2_baseline_s300 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s301 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s302 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s303 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s304 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s305 | 0.9998 | 0.9998 | 500 |
| L3_k2_baseline_s306 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s307 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s308 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s309 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s310 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s311 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s312 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s313 | 0.9403 | 0.9403 | 750 |
| L3_k2_baseline_s314 | 1.0000 | 1.0000 | 750 |
| L3_k2_baseline_s315 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s316 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s317 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s318 | 1.0000 | 1.0000 | 500 |
| L3_k2_baseline_s319 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s300 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s301 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s302 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s303 | 0.9745 | 0.9745 | 500 |
| L4_k2_baseline_s304 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s305 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s306 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s307 | 0.9978 | 0.9978 | 500 |
| L4_k2_baseline_s308 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s309 | 0.9990 | 0.9990 | 500 |
| L4_k2_baseline_s310 | 0.9995 | 0.9995 | 500 |
| L4_k2_baseline_s311 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s312 | 0.9995 | 0.9995 | 500 |
| L4_k2_baseline_s313 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s314 | 0.9995 | 0.9995 | 500 |
| L4_k2_baseline_s315 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s316 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s317 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s318 | 1.0000 | 1.0000 | 500 |
| L4_k2_baseline_s319 | 0.9995 | 0.9995 | 750 |
| L4_k3_baseline_s300 | 0.9990 | 0.9990 | 1000 |
| L4_k3_baseline_s301 | 0.9543 | 0.9543 | 1250 |
| L4_k3_baseline_s302 | 0.9545 | 0.9545 | 1000 |
| L4_k3_baseline_s303 | 0.9930 | 0.9930 | 1250 |
| L4_k3_baseline_s304 | 0.9948 | 0.9948 | 750 |
| L4_k3_baseline_s305 | 0.9992 | 0.9992 | 1500 |
| L4_k3_baseline_s306 | 1.0000 | 1.0000 | 1000 |
| L4_k3_baseline_s307 | 0.9995 | 0.9995 | 1000 |
| L4_k3_baseline_s308 | 0.9988 | 0.9988 | 750 |
| L4_k3_baseline_s309 | 0.9868 | 0.9868 | 1250 |
| L4_k3_baseline_s310 | 1.0000 | 1.0000 | 1000 |
| L4_k3_baseline_s311 | 0.9998 | 0.9998 | 750 |
| L4_k3_baseline_s312 | 1.0000 | 1.0000 | 1250 |
| L4_k3_baseline_s313 | 0.9958 | 0.9958 | 750 |
| L4_k3_baseline_s314 | 0.9990 | 0.9990 | 1000 |
| L4_k3_baseline_s315 | 0.9970 | 0.9970 | 1000 |
| L4_k3_baseline_s316 | 0.9985 | 0.9985 | 1000 |
| L4_k3_baseline_s317 | 0.9440 | 0.9440 | 1500 |
| L4_k3_baseline_s318 | 0.9990 | 0.9990 | 750 |
| L4_k3_baseline_s319 | 0.9995 | 0.9995 | 1000 |
| L5_k2_baseline_s300 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s301 | 0.9770 | 0.9770 | 500 |
| L5_k2_baseline_s302 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s303 | 0.9832 | 0.9832 | 500 |
| L5_k2_baseline_s304 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s305 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s306 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s307 | 0.9998 | 0.9998 | 500 |
| L5_k2_baseline_s308 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s309 | 0.9998 | 0.9998 | 500 |
| L5_k2_baseline_s310 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s311 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s312 | 0.9925 | 0.9925 | 500 |
| L5_k2_baseline_s313 | 0.9968 | 0.9968 | 500 |
| L5_k2_baseline_s314 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s315 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s316 | 0.9810 | 0.9810 | 750 |
| L5_k2_baseline_s317 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s318 | 1.0000 | 1.0000 | 500 |
| L5_k2_baseline_s319 | 1.0000 | 1.0000 | 500 |
| L5_k3_baseline_s300 | 0.9520 | 0.9520 | 1000 |
| L5_k3_baseline_s301 | 0.9985 | 0.9985 | 1000 |
| L5_k3_baseline_s302 | 0.9975 | 0.9975 | 1000 |
| L5_k3_baseline_s303 | 0.9980 | 0.9980 | 1000 |
| L5_k3_baseline_s304 | 0.9752 | 0.9752 | 1500 |
| L5_k3_baseline_s305 | 0.9772 | 0.9772 | 1500 |
| L5_k3_baseline_s306 | 0.9850 | 0.9850 | 1000 |
| L5_k3_baseline_s307 | 1.0000 | 1.0000 | 1000 |
| L5_k3_baseline_s308 | 0.9988 | 0.9988 | 750 |
| L5_k3_baseline_s309 | 0.9575 | 0.9575 | 750 |
| L5_k3_baseline_s310 | 0.9990 | 0.9990 | 1000 |
| L5_k3_baseline_s311 | 0.9375 | 0.9375 | 1500 |
| L5_k3_baseline_s312 | 0.9778 | 0.9778 | 1500 |
| L5_k3_baseline_s313 | 0.9948 | 0.9948 | 1000 |
| L5_k3_baseline_s314 | 0.9968 | 0.9968 | 1000 |
| L5_k3_baseline_s315 | 0.9708 | 0.9708 | 1000 |
| L5_k3_baseline_s316 | 0.9925 | 0.9925 | 750 |
| L5_k3_baseline_s317 | 0.9960 | 0.9960 | 1250 |
| L5_k3_baseline_s318 | 0.9775 | 0.9775 | 1250 |
| L5_k3_baseline_s319 | 0.9985 | 0.9985 | 1000 |
| L6_k2_baseline_s300 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s301 | 1.0000 | 1.0000 | 750 |
| L6_k2_baseline_s302 | 0.9968 | 0.9968 | 500 |
| L6_k2_baseline_s303 | 0.9992 | 0.9992 | 500 |
| L6_k2_baseline_s304 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s305 | 0.9988 | 0.9988 | 500 |
| L6_k2_baseline_s306 | 0.9952 | 0.9952 | 500 |
| L6_k2_baseline_s307 | 0.9998 | 0.9998 | 500 |
| L6_k2_baseline_s308 | 0.9865 | 0.9865 | 500 |
| L6_k2_baseline_s309 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s310 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s311 | 0.9895 | 0.9895 | 500 |
| L6_k2_baseline_s312 | 0.9998 | 0.9998 | 500 |
| L6_k2_baseline_s313 | 0.9908 | 0.9908 | 500 |
| L6_k2_baseline_s314 | 0.9872 | 0.9872 | 500 |
| L6_k2_baseline_s315 | 0.9998 | 0.9998 | 1000 |
| L6_k2_baseline_s316 | 0.9982 | 0.9982 | 500 |
| L6_k2_baseline_s317 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s318 | 1.0000 | 1.0000 | 500 |
| L6_k2_baseline_s319 | 1.0000 | 1.0000 | 500 |
| L6_k3_baseline_s300 | 1.0000 | 1.0000 | 1000 |
| L6_k3_baseline_s301 | 0.9962 | 0.9962 | 1000 |
| L6_k3_baseline_s302 | 0.9507 | 0.9507 | 1000 |
| L6_k3_baseline_s303 | 0.9610 | 0.9610 | 1000 |
| L6_k3_baseline_s304 | 0.9810 | 0.9810 | 750 |
| L6_k3_baseline_s305 | 0.9780 | 0.9780 | 750 |
| L6_k3_baseline_s306 | 0.9998 | 0.9998 | 750 |
| L6_k3_baseline_s307 | 0.9765 | 0.9765 | 1000 |
| L6_k3_baseline_s308 | 0.9537 | 0.9537 | 750 |
| L6_k3_baseline_s309 | 0.9992 | 0.9992 | 750 |
| L6_k3_baseline_s310 | 1.0000 | 1.0000 | 1000 |
| L6_k3_baseline_s311 | 0.9888 | 0.9888 | 1000 |
| L6_k3_baseline_s312 | 0.9810 | 0.9810 | 1500 |
| L6_k3_baseline_s313 | 0.9828 | 0.9828 | 1000 |
| L6_k3_baseline_s314 | 0.9892 | 0.9892 | 1250 |
| L6_k3_baseline_s315 | 0.9998 | 0.9998 | 1000 |
| L6_k3_baseline_s316 | 0.9830 | 0.9830 | 1250 |
| L6_k3_baseline_s317 | 0.9990 | 0.9990 | 1000 |
| L6_k3_baseline_s318 | 0.9995 | 0.9995 | 1500 |
| L6_k3_baseline_s319 | 0.9700 | 0.9700 | 1000 |
| L6_k4_baseline_s300 | 0.9865 | 0.9865 | 1750 |
| L6_k4_baseline_s301 | 0.9965 | 0.9965 | 2250 |
| L6_k4_baseline_s302 | 0.9515 | 0.9515 | 4250 |
| L6_k4_baseline_s303 | 0.9778 | 0.9778 | 2500 |
| L6_k4_baseline_s304 | 0.9645 | 0.9645 | 1750 |
| L6_k4_baseline_s305 | 0.9730 | 0.9730 | 2500 |
| L6_k4_baseline_s306 | 0.9725 | 0.9725 | 1500 |
| L6_k4_baseline_s307 | 0.9685 | 0.9685 | 2750 |
| L6_k4_baseline_s308 | 0.9778 | 0.9778 | 3250 |
| L6_k4_baseline_s309 | 0.9862 | 0.9862 | 1750 |
| L6_k4_baseline_s310 | 0.9325 | 0.9325 | 2000 |
| L6_k4_baseline_s311 | 0.9780 | 0.9780 | 2500 |
| L6_k4_baseline_s312 | 0.9460 | 0.9460 | 2500 |
| L6_k4_baseline_s313 | 0.9728 | 0.9728 | 1750 |
| L6_k4_baseline_s314 | 0.9855 | 0.9855 | 2000 |
| L6_k4_baseline_s315 | 0.9860 | 0.9860 | 1750 |
| L6_k4_baseline_s316 | 0.9792 | 0.9792 | 2250 |
| L6_k4_baseline_s317 | 0.9485 | 0.9485 | 3500 |
| L6_k4_baseline_s318 | 0.9945 | 0.9945 | 1500 |
| L6_k4_baseline_s319 | 0.9870 | 0.9870 | 3000 |
