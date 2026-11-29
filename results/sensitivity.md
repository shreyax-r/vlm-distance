# Sensitivity analyses (not pre-registered)


## qwen

| condition | median AbsRel (angle-only matching) | AbsRel, distance-aware matching | median AbsRel, distance-aware |
|---|---|---|---|
| C0 | 0.736 | 7.727 | 0.735 |
| C1 | 0.727 | 6.752 | 0.718 |
| C2 | 0.419 | 0.452 | 0.371 |
| C3 | 0.207 | 0.237 | 0.188 |
| C5 | 0.263 | 0.303 | 0.225 |

AbsRel over all matched objects (no common-set restriction): C0 12.041, C1 5.656, C2 0.505, C3 0.289, C5 0.354

distance_aware_rel_reduction_C1_C2: 93.3% (95% CI 84.4 to 96.2)

distance_aware_rel_reduction_C2_C3: 47.5% (95% CI 40.2 to 54.0)

pairwise_common_rel_reduction_C1_C2: 91.4% (95% CI 84.8 to 94.6, n=1148 objects)

pairwise_common_rel_reduction_C2_C3: 44.3% (95% CI 39.4 to 48.7, n=857 objects)

## smol

| condition | median AbsRel (angle-only matching) | AbsRel, distance-aware matching | median AbsRel, distance-aware |
|---|---|---|---|
| C0 | 0.308 | 0.467 | 0.304 |
| C1 | 0.303 | 0.410 | 0.296 |
| C2 | 0.481 | 0.547 | 0.440 |
| C3 | 0.239 | 0.300 | 0.219 |
| C5 | 0.267 | 0.349 | 0.254 |

AbsRel over all matched objects (no common-set restriction): C0 0.455, C1 0.415, C2 0.511, C3 0.352, C5 0.361

distance_aware_rel_reduction_C1_C2: -33.2% (95% CI -57.8 to -14.3)

distance_aware_rel_reduction_C2_C3: 45.1% (95% CI 37.0 to 52.5)

pairwise_common_rel_reduction_C1_C2: -32.0% (95% CI -41.1 to -23.5, n=1177 objects)

pairwise_common_rel_reduction_C2_C3: 33.6% (95% CI 29.9 to 37.3, n=1353 objects)
