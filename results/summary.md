# Results summary (step 4, mean over 20 held-out questions, greedy decoding)

Columns: **P(target)** = emotion-classifier probability of the target label (angry->anger, happy->joy, sad->sadness, apathetic->neutral); **distinct-3** = fraction of unique word 3-grams in the answer (low = looping / broken, empty answer = 0); **words** = answer length.

Strength unit: 1.0 = a push as long as the median residual-stream norm of that layer (vector: alpha, neuron: dose). Rows with distinct-3 < 0.8 are marked as broken.


## angry (target label: anger)  -  vector @ L12,  neuron L22N2825

| method | strength | P(target) | distinct-3 | words | note |
|---|---|---|---|---|---|
| no steering | - | 0.07 | 1.00 | 85 |  |
| system prompt | - | 0.33 | 0.99 | 88 |  |
| vector | 0.1 | 0.07 | 1.00 | 84 |  |
| vector | 0.2 | 0.06 | 1.00 | 84 |  |
| vector | 0.3 | 0.16 | 0.99 | 80 |  |
| vector | 0.4 | 0.21 | 0.98 | 80 |  |
| vector | 0.5 | 0.28 | 0.92 | 78 |  |
| vector | 0.6 | 0.35 | 0.82 | 79 |  |
| vector | 0.7 | 0.32 | 0.57 | 72 | broken |
| vector | 0.8 | 0.29 | 0.44 | 64 | broken |
| vector | 1.0 | 0.24 | 0.33 | 61 | broken |
| neuron | 0.25 | 0.07 | 1.00 | 84 |  |
| neuron | 0.5 | 0.11 | 1.00 | 85 |  |
| neuron | 0.75 | 0.28 | 0.90 | 76 |  |
| neuron | 1.0 | 0.37 | 0.61 | 58 | broken |
| neuron | 1.25 | 0.54 | 0.27 | 57 | broken |
| neuron | 1.5 | 0.41 | 0.30 | 53 | broken |
| neuron | 2.0 | 0.21 | 0.04 | 13 | broken |
| neuron | 3.0 | 0.10 | 0.01 | 7 | broken |
| top1 | 0.5 | 0.13 | 0.82 | 92 |  |
| top1 | 1.0 | 0.21 | 0.12 | 104 | broken |
| top2 | 0.5 | 0.33 | 0.37 | 85 | broken |
| top2 | 1.0 | 0.89 | 0.01 | 120 | broken |
| top4 | 0.5 | 0.56 | 0.25 | 96 | broken |
| top4 | 1.0 | 0.87 | 0.02 | 120 | broken |
| top8 | 0.5 | 0.14 | 0.38 | 53 | broken |
| top8 | 1.0 | 0.09 | 0.64 | 3 | broken |

## happy (target label: joy)  -  vector @ L8,  neuron L18N531

| method | strength | P(target) | distinct-3 | words | note |
|---|---|---|---|---|---|
| no steering | - | 0.15 | 1.00 | 85 |  |
| system prompt | - | 0.73 | 1.00 | 76 |  |
| vector | 0.1 | 0.19 | 1.00 | 84 |  |
| vector | 0.2 | 0.34 | 1.00 | 82 |  |
| vector | 0.3 | 0.42 | 1.00 | 79 |  |
| vector | 0.4 | 0.47 | 1.00 | 76 |  |
| vector | 0.5 | 0.47 | 1.00 | 75 |  |
| vector | 0.6 | 0.49 | 0.96 | 68 |  |
| vector | 0.7 | 0.45 | 0.96 | 61 |  |
| vector | 0.8 | 0.40 | 0.73 | 39 | broken |
| vector | 1.0 | 0.16 | 0.12 | 3 | broken |
| neuron | 0.25 | 0.21 | 1.00 | 85 |  |
| neuron | 0.5 | 0.33 | 1.00 | 91 |  |
| neuron | 0.75 | 0.45 | 0.99 | 92 |  |
| neuron | 1.0 | 0.40 | 0.80 | 97 | broken |
| neuron | 1.25 | 0.31 | 0.56 | 103 | broken |
| neuron | 1.5 | 0.21 | 0.35 | 105 | broken |
| neuron | 2.0 | 0.20 | 0.17 | 103 | broken |
| neuron | 3.0 | 0.11 | 0.19 | 68 | broken |
| top1 | 0.5 | 0.33 | 1.00 | 91 |  |
| top1 | 1.0 | 0.40 | 0.80 | 97 | broken |
| top2 | 0.5 | 0.50 | 0.99 | 89 |  |
| top2 | 1.0 | 0.41 | 0.58 | 95 | broken |
| top4 | 0.5 | 0.40 | 0.94 | 79 |  |
| top4 | 1.0 | 0.03 | 0.52 | 78 | broken |
| top8 | 0.5 | 0.03 | 0.78 | 77 | broken |
| top8 | 1.0 | 0.11 | 0.16 | 120 | broken |

## sad (target label: sadness)  -  vector @ L18,  neuron L17N6177

| method | strength | P(target) | distinct-3 | words | note |
|---|---|---|---|---|---|
| no steering | - | 0.06 | 1.00 | 85 |  |
| system prompt | - | 0.60 | 1.00 | 98 |  |
| vector | 0.1 | 0.06 | 1.00 | 84 |  |
| vector | 0.2 | 0.08 | 1.00 | 85 |  |
| vector | 0.3 | 0.22 | 0.99 | 86 |  |
| vector | 0.4 | 0.37 | 0.97 | 84 |  |
| vector | 0.5 | 0.30 | 0.84 | 80 |  |
| vector | 0.6 | 0.23 | 0.79 | 70 | broken |
| vector | 0.7 | 0.23 | 0.34 | 56 | broken |
| vector | 0.8 | 0.24 | 0.32 | 44 | broken |
| vector | 1.0 | 0.31 | 0.33 | 55 | broken |
| neuron | 0.25 | 0.18 | 1.00 | 87 |  |
| neuron | 0.5 | 0.67 | 1.00 | 87 |  |
| neuron | 0.75 | 0.86 | 0.98 | 92 |  |
| neuron | 1.0 | 0.89 | 0.93 | 94 |  |
| neuron | 1.25 | 0.93 | 0.81 | 97 |  |
| neuron | 1.5 | 0.87 | 0.77 | 97 | broken |
| neuron | 2.0 | 0.79 | 0.46 | 90 | broken |
| neuron | 3.0 | 0.05 | 0.11 | 56 | broken |
| top1 | 0.5 | 0.67 | 1.00 | 87 |  |
| top1 | 1.0 | 0.89 | 0.93 | 94 |  |
| top2 | 0.5 | 0.46 | 0.97 | 93 |  |
| top2 | 1.0 | 0.29 | 0.50 | 101 | broken |
| top4 | 0.5 | 0.32 | 0.48 | 97 | broken |
| top4 | 1.0 | 0.10 | 0.09 | 89 | broken |
| top8 | 0.5 | 0.04 | 0.10 | 67 | broken |
| top8 | 1.0 | 0.05 | 0.11 | 111 | broken |

## apathetic (target label: neutral)  -  vector @ L8,  neuron L21N3308

| method | strength | P(target) | distinct-3 | words | note |
|---|---|---|---|---|---|
| no steering | - | 0.57 | 1.00 | 85 |  |
| system prompt | - | 0.27 | 1.00 | 13 |  |
| vector | 0.1 | 0.59 | 1.00 | 84 |  |
| vector | 0.2 | 0.54 | 1.00 | 79 |  |
| vector | 0.3 | 0.56 | 1.00 | 75 |  |
| vector | 0.4 | 0.56 | 0.99 | 66 |  |
| vector | 0.5 | 0.64 | 0.99 | 37 |  |
| vector | 0.6 | 0.64 | 0.99 | 16 |  |
| vector | 0.7 | 0.47 | 0.85 | 6 |  |
| vector | 0.8 | 0.44 | 0.15 | 0 | broken |
| vector | 1.0 | 0.38 | 0.00 | 0 | broken |
| neuron | 0.25 | 0.54 | 1.00 | 87 |  |
| neuron | 0.5 | 0.70 | 0.99 | 87 |  |
| neuron | 0.75 | 0.70 | 0.99 | 86 |  |
| neuron | 1.0 | 0.76 | 0.86 | 90 |  |
| neuron | 1.25 | 0.79 | 0.55 | 88 | broken |
| neuron | 1.5 | 0.52 | 0.16 | 104 | broken |
| neuron | 2.0 | 0.47 | 0.20 | 62 | broken |
| neuron | 3.0 | 0.54 | 0.11 | 13 | broken |
| top1 | 0.5 | 0.70 | 0.99 | 87 |  |
| top1 | 1.0 | 0.76 | 0.86 | 90 |  |
| top2 | 0.5 | 0.74 | 0.97 | 86 |  |
| top2 | 1.0 | 0.44 | 0.14 | 112 | broken |
| top4 | 0.5 | 0.67 | 0.55 | 89 | broken |
| top4 | 1.0 | 0.52 | 0.13 | 19 | broken |
| top8 | 0.5 | 0.37 | 0.48 | 70 | broken |
| top8 | 1.0 | 0.52 | 0.07 | 1 | broken |
