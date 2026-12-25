# Compute-Efficient Adaptive Inference for TinyML Wearable Systems

[![CI](https://github.com/adityakr-010/adaptive-tinyml-har/actions/workflows/ci.yml/badge.svg)](https://github.com/adityakr-010/adaptive-tinyml-har/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Target MCU](https://img.shields.io/badge/Target-STM32F446RE-blue.svg)


**Embedded AI | TinyML | STM32 | C/C++ | TensorFlow Lite Micro | INT8 Quantization**

A human activity recognition system deployed on STM32F446RE that combines Gaussian prototype classification with an INT8 TCN-48, confidence-based routing and deferred feature extraction.


## Key Results

The proposed adaptive inference system was evaluated against a conventional INT8 Temporal Convolutional Network (TCN-48) that performs complete feature extraction and neural network inference for every sensor window.

The adaptive system instead uses a lightweight Gaussian prototype classifier for confident predictions, executing the neural network and extracting additional features only when necessary.

Both systems were evaluated on a physical STM32F446RE operating at 180 MHz using the same 5,011 subject-independent PAMAP2 validation windows.

### Performance Comparison

| Metric | Standalone TCN | Adaptive System | Improvement |
|---|---:|---:|---:|
| Classification accuracy | 93.89% | 92.84% | - 1.05 percentage points |
| Macro F1-score | 93.86% | 92.47% | - 1.39 percentage points |
| Mean inference CPU cycles | 1,935,428 | 871,816 | **54.95% reduction** |
| Mean inference latency | 10.752 ms | 4.843 ms | **2.22x— faster** |
| Median inference latency | 10.744 ms | 2.269 ms | **4.73x— faster** |
| Mean feature extraction cycles | 1,228,755 | 631,849 | **48.58% reduction** |
| Neural network execution frequency | 100% | 25.38% | **74.62% reduction** |
| P95 inference latency | 10.841 ms | 12.452 ms | 14.86% increase |
| Static SRAM usage | 57.68 KiB | 57.68 KiB | Unchanged |

The adaptive system eliminates more than half of the average inference computation while sacrificing only 1.05 percentage points of classification accuracy.

### Adaptive Inference Effectiveness

| Metric | Result |
|---|---:|
| Windows classified without neural network execution | 74.62% |
| Accuracy of predictions handled by the lightweight classifier | 95.96% |
| CPU cycle reduction including sensor window buffering | 51.63% |
| Combined Gaussian and TCN classifier storage | 57.53 KiB |

### Impact of Deferred Feature Extraction

To isolate the contribution of deferred feature extraction, two hybrid configurations were evaluated using the same confidence-based routing mechanism.

| Metric | Full-Feature Hybrid | Adaptive Hybrid |
|---|---:|---:|
| Classification accuracy | 92.84% | 92.84% |
| Mean CPU cycles | 1,468,975 | 871,816 |
| Mean inference latency | 8.161 ms | 4.843 ms |
| Prediction agreement | 100% | 100% |

Extracting expensive features only when required provides an additional **40.65% reduction in CPU cycles** compared with conventional hybrid routing, without changing a single final prediction or confidence margin across all 5,011 evaluated windows.

All computational and latency measurements were obtained directly from the physical microcontroller. Electrical energy savings were not directly measured.

**[Read the Full Technical Report at ](REPORT.md)**

The confidence margin threshold of 41 was selected through an empirical sweep of six candidate thresholds (26, 41, 51, 60, 66 and 76) during model development, balancing classification accuracy and computational efficiency. See the [technical report](REPORT.md#confidence-threshold-selection) for the historical sweep results.

## System Architecture

```mermaid
flowchart TD
    subgraph INPUT["1. Sensor Data Acquisition"]
        A["Wrist IMU"] --> D["Circular Window Buffer"]
        B["Chest IMU"] --> D
        C["Ankle IMU"] --> D
        D --> E["200 Samples · 100 Hz"]
    end

    subgraph FEATURES["2. Feature Processing"]
        E --> F["69 Low-Cost Features"]
        F --> G["Normalization and Multiscale EMA"]
    end

    subgraph INFERENCE["3. Adaptive Inference Engine"]
        G --> H["Gaussian Prototype Classifier<br/>36 Prototypes · 12 Classes"]
        H --> I{"Confidence Margin ≥ 41?"}

        I -->|"Yes · 74.62% of Windows"| J["Early Exit<br/>Gaussian Probabilities"]

        I -->|"No · 25.38% of Windows"| K["Extract 123 Additional Features"]
        K --> L["Construct 4 × 192 Feature State"]
        G --> L
        L --> M["INT8 TCN-48<br/>TensorFlow Lite Micro"]
        M --> N["Neural Network Probabilities"]
    end

    subgraph OUTPUT["4. Prediction Output"]
        J --> O["Temporal Probability Smoothing"]
        N --> O
        O --> P["12-Class Activity Prediction"]
    end

    classDef input fill:#e8eef7,stroke:#64748b,color:#172033
    classDef processing fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef early fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef fallback fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#ede9fe,stroke:#7c3aed,color:#4c1d95

    class A,B,C,D,E input
    class F,G,H processing
    class I decision
    class J early
    class K,L,M,N fallback
    class O,P output
```

## Hardware Performance Analysis

### Accuracy vs. Inference Latency

![Accuracy and latency](figures/accuracy_latency.svg)

The adaptive architecture achieves 92.84% classification accuracy with a mean inference latency of 4.843 ms, delivering a 2.22× speedup over the standalone TCN while sacrificing only 1.05 percentage points of accuracy.

### CPU Cycle Breakdown

![CPU cycle breakdown](figures/cpu_cycle_breakdown.svg)

The adaptive system reduces computational demand through two complementary mechanisms:

- **Confidence-based routing:** Avoids neural network execution for 74.62% of sensor windows.
- **Deferred feature extraction:** Computes expensive signal descriptors only when neural network inference is required.

Deferred feature extraction reduces CPU cycles by a further 40.65% compared with full-feature hybrid routing, preserving identical predictions and confidence margins across all 5,011 validation windows.

## How to run

From the repository root, using Python 3 and a C compiler/CMake on Linux or WSL:

```sh
python -m pip install -r requirements.txt
python scripts/bench.py
python scripts/compare_hybrids.py
cmake -S . -B build/host-check -DCMAKE_BUILD_TYPE=Release
cmake --build build/host-check
ctest --test-dir build/host-check --output-on-failure
python scripts/test_golden.py
```

The benchmark commands analyze included hardware recordings; they do not require a board. For firmware compilation, see [dependency setup](DEPENDENCIES.md), then run `bash build.sh` with `MICRO_ROOT` configured. See [STM32 deployment](README-STM32.md) for flashing and UART replay. Local dependency archives and raw full dataset are not bundled.

## Repository structure

- `scripts/`: benchmark, replay, export and verification utilities (run from repository root).
- `results/`: recorded hardware benchmarks and verification artifacts.
- `models/`: trained and quantized models, preprocessing and development evidence.
- `stm32/`: bare-metal and FreeRTOS firmware.
- `dataset/`: dataset acquisition utilities.
- `figures/`: architecture and benchmark plots.
- `src/`: feature extraction, inference engine and window buffering.
- `src/generated/`: generated model arrays.
- `tests/`: native streaming tests.

## Evaluation scope

The adaptive system improves average latency but increases P95 latency from 10.841 to 12.452 ms. Sitting-to-standing confusion remains a weakness (117 of 388 sitting windows). Electrical energy savings have not been measured.

**[Full technical report](REPORT.md)** |· [STM32 setup](README-STM32.md) |· [Dependencies](DEPENDENCIES.md) |· [License](LICENSE)

## Author

Aditya Kumar


