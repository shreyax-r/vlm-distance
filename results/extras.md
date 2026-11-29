# Exploratory template-only analyses (post hoc, not pre-registered)

Validation frames: 300. Test frames: 5050 (3631 scenes, 14652 objects). AbsRel here is over all matched objects of each condition.


## Detector settings on validation frames (C4, predicted depth)

| setting | boxes/frame | AbsRel | coverage % | Dist-Acc@25 % | precision % | halluc % | F1(Dist-Acc, precision) |
|---|---|---|---|---|---|---|---|
| t0.3_n0.0 | 5.5 | 0.502 | 81.5 | 23.1 | 39.0 | 45.0 | 0.290 |
| t0.3_n0.5 | 5.0 | 0.508 | 81.7 | 24.2 | 41.8 | 45.4 | 0.307 |
| t0.4_n0.0 | 3.1 | 0.578 | 73.5 | 19.3 | 55.2 | 34.1 | 0.286 |
| t0.4_n0.5 | 3.1 | 0.579 | 73.5 | 19.3 | 55.3 | 34.2 | 0.286 |
| t0.5_n0.0 | 1.7 | 0.582 | 54.4 | 13.3 | 68.1 | 23.4 | 0.223 |
| t0.5_n0.5 | 1.7 | 0.582 | 54.4 | 13.3 | 68.1 | 23.4 | 0.223 |
| t0.6_n0.0 | 0.9 | 0.554 | 32.6 | 6.7 | 75.0 | 16.4 | 0.122 |
| t0.6_n0.5 | 0.9 | 0.554 | 32.6 | 6.7 | 75.0 | 16.4 | 0.122 |

Selected on validation: **t0.3_n0.5** (main study used t0.3_n0.0).

## Depth calibration fitted on validation (502 matched objects)

scale factor (median GT/predicted) = 0.730; log-log fit: log d* = -0.062 + 0.760 log d_hat.

## Test frames: template conditions (no VLM)

| condition | AbsRel [95% CI] | coverage % | Dist-Acc@25 % | precision % | halluc % |
|---|---|---|---|---|---|
| C4 [t0.3_n0.0] | 0.507 [0.496, 0.518] | 73.1 | 22.7 | 42.5 | 44.0 |
| C4s sensor depth [t0.3_n0.0] | 0.358 [0.349, 0.367] | 73.4 | 34.8 | 42.0 | 44.2 |
| P class-median prior [t0.3_n0.0] | 0.465 [0.456, 0.475] | 94.7 | 34.6 | 38.1 | 36.7 |
| C4 [t0.3_n0.5] | 0.517 [0.506, 0.529] | 73.4 | 22.3 | 44.6 | 44.1 |
| C4s sensor depth [t0.3_n0.5] | 0.361 [0.351, 0.370] | 73.7 | 35.5 | 44.0 | 44.3 |
| P class-median prior [t0.3_n0.5] | 0.466 [0.456, 0.475] | 93.8 | 34.2 | 40.9 | 37.5 |
| C4 + scale calibration [t0.3_n0.0] | 0.309 [0.301, 0.316] | 73.1 | 40.9 | 42.5 | 44.0 |
| C4 + loglog calibration [t0.3_n0.0] | 0.326 [0.319, 0.333] | 73.1 | 37.7 | 42.5 | 44.0 |
| C4 [t0.4_n0.0] | 0.554 [0.541, 0.567] | 66.6 | 18.5 | 57.1 | 32.8 |
| C4 [t0.4_n0.5] | 0.554 [0.541, 0.567] | 66.4 | 18.4 | 57.1 | 32.9 |
| C4 [t0.5_n0.0] | 0.562 [0.548, 0.576] | 49.5 | 13.1 | 70.5 | 21.1 |
| C4 [t0.5_n0.5] | 0.562 [0.548, 0.576] | 49.5 | 13.1 | 70.5 | 21.1 |
| C4 [t0.6_n0.0] | 0.545 [0.530, 0.562] | 30.4 | 7.2 | 82.2 | 11.9 |
| C4 [t0.6_n0.5] | 0.545 [0.530, 0.562] | 30.4 | 7.2 | 82.2 | 11.9 |

## Where the template's predictions go (default setting, test frames)

predictions 25222: matched 10713 (42.5%), extra objects of a class that is in the frame (duplicates or wrong place) 3418 (13.6%), class absent from the frame 11091 (44.0%). Ground-truth objects 14652, missed 3939 (26.9%).

### Predicted / true distance by true-distance bin (median ratio; 1.0 = unbiased)

| bin (m) | n | C4 predicted depth | C4s sensor depth |
|---|---|---|---|
| 0.5-1.5 | 3598 | 1.66 | 1.36 |
| 1.5-2.5 | 3816 | 1.29 | 1.12 |
| 2.5-3.5 | 2044 | 1.06 | 0.90 |
| 3.5-4.5 | 987 | 0.84 | 0.69 |
| 4.5-6.0 | 268 | 0.63 | 0.52 |

Consistency check against the main study's cached perception (1000 frames): same number of lines in 1000 frames, max |distance difference| 0.00e+00 m.
