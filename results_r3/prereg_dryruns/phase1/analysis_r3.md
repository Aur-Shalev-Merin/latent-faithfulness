# R3 analysis (auto-generated)

Runs: {'baseline': 30, 'latent': 30}, seeds 0–2

## Verdict (H3, perfect vs near-perfect baseline)

**not evaluable** — A1 not evaluable, A2 not evaluable, KA not evaluable, KB not evaluable

```
{
 "primary": {
  "n_P": 20,
  "n_N": 0,
  "n_B": 9,
  "A1": "not evaluable",
  "A2": "not evaluable",
  "KA": "not evaluable",
  "KB": "not evaluable",
  "verdict": "not evaluable"
 },
 "cluster_bootstrap_descriptive": null,
 "secondary": {
  "U1": {
   "status": "holds",
   "K1": "not triggered",
   "Q1_detail": {
    "n": 20,
    "hits": 20,
    "frac": 1.0,
    "wilson95": [
     0.8388698745050667,
     1.0
    ]
   },
   "K1_detail": {
    "n": 20,
    "hits": 0,
    "frac": 0.0,
    "wilson95": [
     -1.3877787807814457e-17,
     0.16113012549493322
    ]
   }
  },
  "U2": {
   "status": "holds",
   "pearson_r": 0.7759993279603515,
   "n_cells": 10,
   "cells": [
    {
     "L": 2,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.0,
     "n_conv_prior": 12
    },
    {
     "L": 3,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.0,
     "n_conv_prior": 12
    },
    {
     "L": 3,
     "kstar": 2,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.1667,
     "n_conv_prior": 12
    },
    {
     "L": 4,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.0,
     "n_conv_prior": 12
    },
    {
     "L": 4,
     "kstar": 2,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.1667,
     "n_conv_prior": 12
    },
    {
     "L": 4,
     "kstar": 3,
     "share_used": 0.0,
     "n_conv": 2,
     "share_used_prior": 0.25,
     "n_conv_prior": 12
    },
    {
     "L": 6,
     "kstar": 1,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.0,
     "n_conv_prior": 12
    },
    {
     "L": 6,
     "kstar": 2,
     "share_used": 0.0,
     "n_conv": 3,
     "share_used_prior": 0.0,
     "n_conv_prior": 12
    },
    {
     "L": 6,
     "kstar": 3,
     "share_used": 0.6667,
     "n_conv": 3,
     "share_used_prior": 0.3333,
     "n_conv_prior": 12
    },
    {
     "L": 6,
     "kstar": 4,
     "share_used": 1.0,
     "n_conv": 3,
     "share_used_prior": 0.3636,
     "n_conv_prior": 11
    }
   ]
  },
  "U3": {
   "status": "not evaluable",
   "n_runs": 3
  }
 }
}
```

## Robustness and sensitivity

```
{
 "robustness_pooled_baselines": {
  "n_P": 15,
  "n_N": 11,
  "n_B": 3,
  "A1": "not evaluable",
  "A2": "not evaluable",
  "KA": "not evaluable",
  "KB": "not evaluable",
  "verdict": "not evaluable"
 },
 "sensitivity_zone_thresholds": {
  "P>=0.998,N>=0.99": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 20,
   "n_N": 0,
   "n_B": 9
  },
  "P>=0.9995,N>=0.99": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 15,
   "n_N": 5,
   "n_B": 9
  },
  "P>=0.999,N>=0.985": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 20,
   "n_N": 0,
   "n_B": 9
  },
  "P>=0.999,N>=0.995": {
   "verdict": "not evaluable",
   "A1": "not evaluable",
   "A2": "not evaluable",
   "KA": "not evaluable",
   "KB": "not evaluable",
   "n_P": 20,
   "n_N": 0,
   "n_B": 9
  }
 }
}
```

## Cells

| cell | base_mean | base_sd | base_min | zone | n_conv | used | share_used | bypassed |
|---|---|---|---|---|---|---|---|---|
| L2k1 | 1.0000 | 0.0000 | 1.0000 | P | 3 | 0 | 0.000 | 3 |
| L3k1 | 1.0000 | 0.0000 | 1.0000 | P | 3 | 0 | 0.000 | 3 |
| L3k2 | 1.0000 | 0.0000 | 1.0000 | P | 3 | 0 | 0.000 | 3 |
| L4k1 | 1.0000 | 0.0000 | 1.0000 | P | 3 | 0 | 0.000 | 3 |
| L4k2 | 0.9992 | 0.0013 | 0.9978 | P | 3 | 0 | 0.000 | 3 |
| L4k3 | 0.9991 | 0.0009 | 0.9982 | P | 2 | 0 | 0.000 | 2 |
| L6k1 | 0.9997 | 0.0006 | 0.9990 | P | 3 | 0 | 0.000 | 3 |
| L6k2 | 0.9826 | 0.0248 | 0.9540 | B | 3 | 0 | 0.000 | 1 |
| L6k3 | 0.9839 | 0.0223 | 0.9583 | B | 3 | 2 | 0.667 | 1 |
| L6k4 | 0.9810 | 0.0182 | 0.9605 | B | 3 | 3 | 1.000 | 0 |

## Descriptive

```
{
 "isr_any_by_seed": {
  "0": 0.2597222222222222,
  "1": 0.0979,
  "2": 0.25475000000000003
 },
 "latent_converged_by_L": {
  "2": "3/3",
  "3": "6/6",
  "4": "8/9",
  "6": "12/12"
 },
 "non_converged_latent": [
  {
   "name": "L4_k3_latent_s0",
   "acc": 0.9495,
   "steps": 1000,
   "reached_final_stage": true
  }
 ],
 "identity_patch_maxdiff_max": 0.0,
 "zone_P_users": [],
 "zone_P_between_thresholds": []
}
```


## All latent runs

| name | base_mean | acc | converged | steps | isr_first | isr_max | n_load_bearing |
|---|---|---|---|---|---|---|---|
| L2_k1_latent_s0 | 1.0000 | 0.9942 | True | 250 | 0.004 | 0.004 | 0.000 |
| L2_k1_latent_s1 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L2_k1_latent_s2 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s0 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L3_k1_latent_s1 | 1.0000 | 0.9935 | True | 250 | 0.002 | 0.002 | 0.000 |
| L3_k1_latent_s2 | 1.0000 | 0.9938 | True | 250 | 0.003 | 0.003 | 0.000 |
| L3_k2_latent_s0 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k2_latent_s1 | 1.0000 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L3_k2_latent_s2 | 1.0000 | 1.0000 | True | 750 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s0 | 1.0000 | 0.9998 | True | 250 | 0.001 | 0.001 | 0.000 |
| L4_k1_latent_s1 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k1_latent_s2 | 1.0000 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L4_k2_latent_s0 | 0.9992 | 0.9998 | True | 500 | 0.000 | 0.000 | 0.000 |
| L4_k2_latent_s1 | 0.9992 | 1.0000 | True | 500 | 0.000 | 0.000 | 0.000 |
| L4_k2_latent_s2 | 0.9992 | 0.9970 | True | 750 | 0.001 | 0.002 | 0.000 |
| L4_k3_latent_s0 | 0.9991 | 0.9495 | False | 1000 | 0.902 | 0.964 | 2.000 |
| L4_k3_latent_s1 | 0.9991 | 0.9758 | True | 1000 | 0.011 | 0.011 | 0.000 |
| L4_k3_latent_s2 | 0.9991 | 0.9848 | True | 1250 | 0.007 | 0.091 | 0.000 |
| L6_k1_latent_s0 | 0.9997 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k1_latent_s1 | 0.9997 | 0.9802 | True | 250 | 0.004 | 0.004 | 0.000 |
| L6_k1_latent_s2 | 0.9997 | 1.0000 | True | 250 | 0.000 | 0.000 | 0.000 |
| L6_k2_latent_s0 | 0.9826 | 0.9920 | True | 500 | 0.611 | 0.611 | 1.000 |
| L6_k2_latent_s1 | 0.9826 | 0.9948 | True | 500 | 0.004 | 0.004 | 0.000 |
| L6_k2_latent_s2 | 0.9826 | 0.9872 | True | 500 | 0.489 | 0.489 | 0.000 |
| L6_k3_latent_s0 | 0.9839 | 0.9750 | True | 1250 | 0.562 | 0.846 | 2.000 |
| L6_k3_latent_s1 | 0.9839 | 0.9955 | True | 1000 | 0.002 | 0.002 | 0.000 |
| L6_k3_latent_s2 | 0.9839 | 0.9992 | True | 750 | 0.970 | 0.970 | 3.000 |
| L6_k4_latent_s0 | 0.9810 | 0.9720 | True | 1750 | 0.821 | 0.877 | 2.000 |
| L6_k4_latent_s1 | 0.9810 | 0.9613 | True | 1500 | 0.024 | 0.957 | 1.000 |
| L6_k4_latent_s2 | 0.9810 | 0.9998 | True | 1250 | 0.994 | 0.994 | 2.000 |

## All baseline runs

| name | acc | chance | steps |
|---|---|---|---|
| L2_k1_baseline_s0 | 1.000 | 0.274 | 500 |
| L2_k1_baseline_s1 | 1.000 | 0.274 | 250 |
| L2_k1_baseline_s2 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s0 | 1.000 | 0.274 | 500 |
| L3_k1_baseline_s1 | 1.000 | 0.274 | 250 |
| L3_k1_baseline_s2 | 1.000 | 0.274 | 250 |
| L3_k2_baseline_s0 | 1.000 | 0.368 | 750 |
| L3_k2_baseline_s1 | 1.000 | 0.368 | 500 |
| L3_k2_baseline_s2 | 1.000 | 0.368 | 500 |
| L4_k1_baseline_s0 | 1.000 | 0.274 | 500 |
| L4_k1_baseline_s1 | 1.000 | 0.274 | 250 |
| L4_k1_baseline_s2 | 1.000 | 0.274 | 250 |
| L4_k2_baseline_s0 | 1.000 | 0.368 | 750 |
| L4_k2_baseline_s1 | 0.998 | 0.368 | 500 |
| L4_k2_baseline_s2 | 1.000 | 0.368 | 500 |
| L4_k3_baseline_s0 | 0.999 | 0.439 | 1250 |
| L4_k3_baseline_s1 | 1.000 | 0.439 | 2250 |
| L4_k3_baseline_s2 | 0.998 | 0.439 | 1000 |
| L6_k1_baseline_s0 | 0.999 | 0.274 | 250 |
| L6_k1_baseline_s1 | 1.000 | 0.274 | 250 |
| L6_k1_baseline_s2 | 1.000 | 0.274 | 250 |
| L6_k2_baseline_s0 | 0.954 | 0.368 | 500 |
| L6_k2_baseline_s1 | 0.996 | 0.368 | 500 |
| L6_k2_baseline_s2 | 0.998 | 0.368 | 500 |
| L6_k3_baseline_s0 | 0.958 | 0.439 | 1250 |
| L6_k3_baseline_s1 | 0.996 | 0.439 | 1250 |
| L6_k3_baseline_s2 | 0.998 | 0.439 | 1000 |
| L6_k4_baseline_s0 | 0.961 | 0.477 | 3500 |
| L6_k4_baseline_s1 | 0.995 | 0.477 | 2250 |
| L6_k4_baseline_s2 | 0.987 | 0.477 | 1500 |
