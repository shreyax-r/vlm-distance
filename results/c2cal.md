# C2cal: C2 with calibrated supplied distances (post hoc, not pre-registered)


## Qwen2.5-VL-3B: 1000 frames, 1076 objects in the common set of C1, C2 and C2cal

| condition | AbsRel [95% CI] | coverage % | Dist-Acc@25 % | precision % | halluc % | median AbsRel |
|---|---|---|---|---|---|---|
| C1 | 6.336 [3.551, 9.874] | 49.8 | 1.2 | 47.9 | 38.6 | 0.747 |
| C2 | 0.520 [0.484, 0.557] | 66.7 | 22.1 | 42.5 | 44.4 | 0.399 |
| C2cal | 0.317 [0.291, 0.344] | 64.1 | 36.6 | 42.9 | 44.7 | 0.213 |

Relative AbsRel reduction C1 to C2cal: 95.0% (95% CI 91.0 to 96.9); C2 to C2cal: 39.0% (95% CI 35.2 to 42.7).
C2cal minus C1 (points): coverage 14.3, precision -4.9, hallucination 6.1.
Copy error of C2cal: median 0.000 over 3911 pairs. Parse failures: {'C1': 16, 'C2': 14, 'C2cal': 18}.
Pre-registered H2 rule applied to C2cal: does not hold (post hoc).

## SmolVLM2-2.2B: 1000 frames, 1145 objects in the common set of C1, C2 and C2cal

| condition | AbsRel [95% CI] | coverage % | Dist-Acc@25 % | precision % | halluc % | median AbsRel |
|---|---|---|---|---|---|---|
| C1 | 0.414 [0.393, 0.435] | 47.5 | 14.5 | 41.6 | 45.1 | 0.373 |
| C2 | 0.540 [0.506, 0.576] | 73.0 | 24.4 | 34.5 | 49.1 | 0.405 |
| C2cal | 0.328 [0.299, 0.359] | 72.0 | 39.3 | 33.2 | 49.4 | 0.219 |

Relative AbsRel reduction C1 to C2cal: 20.8% (95% CI 12.5 to 28.0); C2 to C2cal: 39.3% (95% CI 34.5 to 43.8).
C2cal minus C1 (points): coverage 24.4, precision -8.4, hallucination 4.2.
Copy error of C2cal: median 0.000 over 4467 pairs. Parse failures: {'C1': 3, 'C2': 0, 'C2cal': 7}.
Pre-registered H2 rule applied to C2cal: does not hold (post hoc).
