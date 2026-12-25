# Compute-Efficient Adaptive Inference for TinyML Wearable Systems

Aditya Kumar

## 1. Overview and objective

Wearable activity recognition requires repeated inference under constrained memory and computational budgets. This project investigates whether a low-cost classifier can handle easy windows while reserving neural inference and expensive signal descriptors for ambiguous windows. The deployed system combines a Gaussian radial-basis prototype classifier and an INT8 temporal convolutional network (TCN) on an STM32F446RE. On 5,011 validation windows, it achieves 92.84% accuracy and 54.95% fewer inference cycles than the standalone TCN. Cycle savings are a computational result, not a direct measurement of electrical energy.

## 2. Dataset and experimental protocol

PAMAP2 [1] contains multisensor recordings of physical activities. The selected configuration uses 100 Hz sampling, two-second windows (200 samples), and a one-second hop (100 samples). The input comprises 40 channels, including heart rate and measurements from wrist, chest and ankle sensor units. The 12 activity codes are 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17 and 24: lying, sitting, standing, walking, running, cycling, Nordic walking, ascending stairs, descending stairs, vacuum cleaning, ironing and rope jumping.

| Partition | Subjects |
|---|---|
| Training | 101, 103, 104, 106, 109 |
| Validation | 105, 107 |
| Reserved test | 102, 108 |

The partition is subject-independent; the final reported hardware results are validation results, not reserved-test or completed leave-one-subject-out results. Validation informed model selection. Missing values are handled before feature extraction; the replay program segments activity bouts and the firmware maintains the streaming window. The model configuration is recorded in `models/manifest.json`.

## 3. Feature representation

Each sensor site contributes 64 descriptors, of which 23 are inexpensive and 41 are deferred candidates. Across three sites this yields 192 descriptors, partitioned into 69 inexpensive and 123 expensive descriptors. Statistical and spectral features are normalized using exported preprocessing parameters. The firmware applies a signed logarithmic transform followed by standardization and clipping:

```math
z_j=\mathrm{clip}\left(\frac{\mathrm{sign}(x_j)\log(1+|x_j|)-\mu_j}{\sigma_j},-6,6\right).
```

Four temporal scales are maintained with coefficients 0, 0.5, 0.85 and 0.96:

```math
s_{h,j}(t)=\alpha_h s_{h,j}(t-1)+(1-\alpha_h)z_j(t).
```

The Gaussian input uses the mean of the current and first EMA rows for the 69 inexpensive features. The logical neural input is four rows of 192 features (768 elements). In the hybrid fallback, expensive features are current-window values repeated across all four rows; inexpensive features retain their temporal histories. The standalone TCN instead uses full EMA histories.

## 4. Classifier development

Early development explored classical classifiers and lightweight neural architectures. These development-stage numbers are not interchangeable with final MCU results.

| Classical approach | Development accuracy |
|---|---:|
| Random forest (20 trees) | 89.66% |
| Gaussian prototype classifier | 90.68% |

| Neural architecture | Development accuracy | Model storage |
|---|---:|---:|
| TCN-48 | 94.04% | 53.66 KiB |
| Residual CNN-64 | 93.90% | 79.16 KiB |
| Hybrid TCN-GRU-32 | 92.35% | — |

The TCN-48 was selected for its accuracy and compact footprint. Training experiments included knowledge distillation, subject-balanced training and supervised contrastive learning. The combined training configuration reached 94.28% development accuracy (94.07% macro F1); distillation alone reached 94.17%. INT8 quantization and TensorFlow Lite Micro enable deployment. Development evidence is retained under `models/evidence/`; exported models for seeds 17 and 43 are included. The final benchmark is reported separately below.

## 5. Gaussian routing mathematics

The cheap input is quantized to signed integers. For each of 36 prototypes, the firmware computes squared Euclidean distance and a Gaussian radial-basis response:

```math
d_k=\sum_{j=1}^{69}(q_j-c_{kj})^2,\qquad r_k=\exp(-d_k/b).
```

Class scores combine the responses using learned weights and biases (with exported weight scaling):

```math
s_c=\beta_c+\lambda\sum_{k=1}^{36}w_{kc}r_k.
```

The scores are multiplied by 128, rounded and saturated to signed INT8. The routing margin is the difference between the two largest quantized scores. The Gaussian probability distribution is obtained by softmax of the quantized scores divided by 16. A margin of at least 41 accepts the Gaussian path; a lower margin invokes the TCN. This margin is a routing score, not a calibrated probability of correctness.

## 6. Adaptive inference and deferred computation

![System architecture](figures/architecture.svg)

The four evaluated modes isolate the contribution of routing and deferred extraction:

| Mode | Feature computation | Classifier |
|---|---|---|
| 0 | Cheap only | Gaussian |
| 1 | All features, full temporal histories | TCN |
| 2 | All features upfront | Gaussian or TCN |
| 3 | Cheap first, expensive only on fallback | Gaussian or TCN |

Both hybrid modes use the same fallback feature representation. The distinction is when the expensive descriptors are computed. This avoids attributing changes in the neural input representation to deferred computation alone.

The selected probability vector is temporally smoothed using the previous normalized class distribution:

```math
u_c(t)=p_c(t)\left(0.9\pi_c(t-1)+\frac{0.1}{12}\right),\qquad \pi_c(t)=\frac{u_c(t)}{\sum_i u_i(t)}.
```

The initial prior is uniform. The final label is the maximum posterior class. This reduces isolated changes but can delay recognition of transitions.

## 7. Embedded implementation

The NUCLEO-F446RE uses an ARM Cortex-M4F at 180 MHz, 512 KiB flash and 128 KiB SRAM. The firmware receives UART packets containing raw samples, sequence numbers, timestamps and CRC32. It performs missing-value handling, circular buffering, feature extraction, routing, TFLM inference and smoothing on the MCU. ARM DWT counters measure processing stages. The UART replay host supplies prerecorded data; its scheduling and sample waiting time are not included in inference latency.

The optimized feature pipeline replaces a costly direct spectral calculation with a 200-point mixed-radix FFT, shares intermediate calculations across cheap and deferred passes, caches half-window computations, uses an inline Shell sort for quantiles, and reduces modulo indexing and software double-precision operations. The firmware uses single-precision arithmetic where appropriate and compiler optimization. Bare-metal and FreeRTOS implementations are included; the latter uses interrupt-driven receive and task-based processing/reporting. Comparative results below use bare-metal runs only.

## 8. Hardware results

All four configurations use the same 5,011 validation windows at 180 MHz.

| Metric | Gaussian | Standalone TCN | Full-feature hybrid | Adaptive hybrid |
|---|---:|---:|---:|---:|
| Accuracy (%) | 88.57 | 93.89 | 92.84 | 92.84 |
| Macro F1 (%) | 87.98 | 93.86 | 92.47 | 92.47 |
| Mean latency (ms) | 2.291 | 10.752 | 8.161 | 4.843 |
| Median latency (ms) | 2.291 | 10.744 | 7.218 | 2.269 |
| P95 latency (ms) | 2.297 | 10.841 | 11.040 | 12.452 |
| Maximum latency (ms) | 2.372 | 10.964 | 11.210 | 12.623 |
| Mean inference cycles | 412,396 | 1,935,428 | 1,468,975 | 871,816 |

![Accuracy versus latency](figures/accuracy_latency.svg)

Inference cycle reduction is calculated as one minus the ratio of adaptive to standalone mean cycles. This yields 54.95%; including the measured per-hop buffer maintenance estimate yields 51.63%. The adaptive system is 2.22 times faster on average and 4.73 times faster at the median, at a cost of 1.05 percentage points of accuracy compared with the standalone TCN. It improves accuracy by 4.27 percentage points over Gaussian-only inference.

## 9. Component-level analysis

| Mean cycles | Standalone TCN | Full-feature hybrid | Adaptive hybrid |
|---|---:|---:|---:|
| Initial features | 1,228,754 | 1,229,655 | 343,961 |
| Router / EMA | 11,487 | 56,992 | 57,007 |
| Deferred stage | 1 | 295 | 287,888 |
| TCN | 687,698 | 174,650 | 175,625 |
| Smoothing | 7,334 | 7,196 | 7,159 |

![CPU cycle breakdown](figures/cpu_cycle_breakdown.svg)

The Gaussian path handles 74.62% of windows with 95.96% final early-path accuracy. The remaining windows invoke the neural fallback. Combined feature-stage cycles fall by 48.58% relative to standalone TCN. Deferred extraction provides a further 40.65% reduction in total inference cycles relative to full-feature hybrid routing.

## 10. Equivalence and latency distribution

Matching records by file and sequence gives 5,011 identical final predictions and 5,011 identical margins between the hybrid modes. No window is corrected or regressed by deferring features. This verifies output equivalence for the recorded workload, not bitwise equality of all intermediate tensors or general equivalence for every possible input.

![Latency distribution](figures/latency_cdf.svg)

The adaptive path improves average latency but raises P95 latency to 12.452 ms because fallback windows require both routing and additional computation. The observed maximum is below the one-second hop, but this is not a formal worst-case execution-time guarantee.

## 11. Class-level performance and principal weakness

![Confusion matrix](figures/confusion_matrix.svg)

The clearest class-level weakness is sitting versus standing: **117 of 388 true sitting windows (30.15%) are predicted as standing**. This percentage is computed using the true sitting class as the denominator. Both activities can exhibit low motion and similar short-window statistics; sensor orientation and temporal smoothing may also contribute. These are plausible explanations, not isolated experimental findings. A targeted follow-up would compare gravity/orientation descriptors and class-specific errors before and after smoothing, then evaluate posture-sensitive features on held-out subjects. Aggregate accuracy alone hides this weakness.

## 12. Memory utilization

| Metric | Gaussian | Standalone TCN | Full-feature hybrid | Adaptive hybrid |
|---|---:|---:|---:|---:|
| Static SRAM (KiB) | 45.14 | 57.68 | 57.68 | 57.68 |
| Linked flash (KiB) | 25.23 | 189.75 | 194.21 | 194.23 |

The combined classifier storage is 57.53 KiB and the reserved TFLM tensor arena is 12 KiB. The arena is included in static SRAM, not added to it again. Linked firmware flash includes code and supporting runtime components, not just model weights. Static SRAM is not a measurement of peak dynamic stack usage.


## Confidence Threshold Selection

The confidence margin threshold was selected through an empirical sweep of six candidate values during software model development. The objective was to balance classification accuracy against computational efficiency by controlling the frequency of neural network execution.

| Confidence threshold | Validation accuracy | Early-exit coverage |
|---:|---:|---:|
| 26 | 92.28% | 84.63% |
| **41** | **93.06%** | **74.62%** |
| 51 | 93.17% | 63.84% |
| 60 | 93.12% | 53.26% |
| 66 | 93.12% | 44.72% |
| 76 | 93.16% | 34.60% |

A threshold of 41 was selected as the operating point. Increasing the threshold from 26 to 41 improved validation accuracy by 0.78 percentage points. Increasing it further to 51 provided only an additional 0.11 percentage points of accuracy while reducing early-exit coverage by 10.78 percentage points.

Higher thresholds exhibited diminishing accuracy returns while increasing neural network execution frequency. Consequently, 41 was selected as a practical compromise between classification accuracy and computational efficiency.

These historical software-development results are reported separately from the final STM32 hardware benchmarks. The original sweep logs have not been independently recovered.

## 13. Scope and limitations

The results are physical-MCU replay measurements on validation subjects. Reserved-subject testing, threshold sensitivity, live sensor acquisition, physical energy measurement and peak stack verification are outside the completed benchmark. The FreeRTOS Gaussian recording contains fewer windows than the four matched bare-metal recordings and is retained separately without comparative claims. The selected threshold is 41, based on the historical software-development threshold sweep; hardware threshold sensitivity was not evaluated. Energy savings require synchronized voltage/current measurements rather than extrapolation from CPU cycles.

## 14. Reproduction and references

Run `python scripts/bench.py` and `python scripts/compare_hybrids.py` from the repository root to reproduce the recorded benchmark summaries. See [README](README.md) for native tests and [STM32 setup](README-STM32.md) for hardware replay. The archived model manifest contains historical development status fields; the recorded hardware CSVs are the evidence for the later MCU validation.

[1] A. Reiss and D. Stricker, PAMAP2 Physical Activity Monitoring Dataset, UCI Machine Learning Repository, 2012. DOI: 10.24432/C5NW2H.

[2] S. Teerapittayanon, B. McDanel and H. T. Kung, BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks, ICPR, 2016. Related early-exit approach.

[3] F. J. OrdÃ³Ã±ez and D. Roggen, Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition, Sensors, 2016. Related wearable recognition work.

[4] J. Lin et al., MCUNet: Tiny Deep Learning on IoT Devices, NeurIPS, 2020. Related resource-constrained inference work.



