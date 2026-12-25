# Adaptive TinyML — Human Activity Recognition

Resource-aware embedded AI on STM32F446RE using Gaussian prototype classification, INT8 Temporal Convolutional Networks, confidence-based routing and deferred feature extraction.

**92.84% accuracy | 54.95% fewer CPU cycles | 4.843 ms mean inference latency**

## Overview

An adaptive TinyML inference system that dynamically adjusts computational workload according to classification confidence.

A lightweight Gaussian classifier handles confident predictions, while uncertain predictions trigger additional feature extraction and an INT8 TCN. This reduces computational overhead without requiring neural network execution for every sensor window.

The system recognizes 12 human activities using the PAMAP2 dataset and runs on a physical STM32F446RE microcontroller.

Read full Technical Report here : [Technical Report](REPORT.md)

## System Architecture

![Architecture](figures/architecture.svg)

## Key Features

- 12-class human activity recognition
- Gaussian classifier with 36 prototypes
- INT8 quantized TCN-48
- Confidence-based adaptive inference
- Deferred feature extraction
- Multiscale exponential moving averages
- Circular sensor window buffering
- Temporal prediction smoothing
- Bare-metal and FreeRTOS firmware implementations
- UART-based sensor data replay
- ARM DWT hardware cycle profiling

## Hardware Benchmark

Platform: STM32F446RE at 180 MHz

Evaluation: 5,011 subject-independent validation windows from PAMAP2.

| Configuration | Accuracy | Mean latency | CPU cycles |
|---|---:|---:|---:|
| Gaussian classifier | 88.57% | 2.291 ms | 412,396 |
| Standalone TCN | 93.89% | 10.752 ms | 1,935,428 |
| Full-feature hybrid | 92.84% | 8.161 ms | 1,468,975 |
| Adaptive hybrid | **92.84%** | **4.843 ms** | **871,816** |

### Accuracy vs Latency

![Accuracy vs Latency](figures/accuracy_latency.svg)

### CPU Cycle Breakdown

![CPU Cycle Breakdown](figures/cpu_cycle_breakdown.svg)

### Adaptive Inference Performance

| Metric | Result |
|---|---:|
| Inference CPU cycle reduction | 54.95% |
| Cycle reduction including buffering | 51.63% |
| Feature extraction cycle reduction | 48.58% |
| Neural network execution reduction | 74.62% |
| Early-exit accuracy | 95.96% |
| Mean processing speedup | 2.22x |
| Median processing speedup | 4.73x |
| Prediction agreement between hybrid configurations | 100% |

Reductions are relative to the standalone TCN.

Deferred feature extraction provides an additional 40.65% cycle reduction compared with full-feature hybrid routing, while preserving identical final predictions across all 5,011 validation windows.

### Latency Distribution

![Latency Distribution](figures/latency_cdf.svg)

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.svg)

## Memory Footprint

| Component | Memory |
|---|---:|
| Combined classifier storage | 57.53 KiB |
| TFLite Micro tensor arena | 12 KiB |
| Static SRAM usage | 57.68 KiB |
| Linked firmware flash usage | 194.23 KiB |
| Available SRAM | 128 KiB |
| Available flash | 512 KiB |

## Hardware Platform

- NUCLEO-F446RE
- ARM Cortex-M4F
- 180 MHz system clock
- 512 KiB flash
- 128 KiB SRAM
- ST-LINK
- UART communication

## Technology Stack

| Category | Technologies |
|---|---|
| Embedded firmware | C, C++, ARM Cortex-M4 |
| Operating systems | Bare-metal, FreeRTOS |
| Machine learning | Python, TensorFlow, Scikit-learn |
| Embedded inference | TensorFlow Lite Micro |
| Model optimization | INT8 quantization, knowledge distillation, supervised contrastive learning |
| Communication | UART, CRC32 |
| Profiling | ARM DWT cycle counter |
| Build tools | ARM GNU Toolchain, CMake, Make, OpenOCD |
| Dataset | PAMAP2 |

## Repository Structure

| Path | Description |
|---|---|
| stm32/ | MCU firmware, startup code, linker script and FreeRTOS |
| models/ | Trained models, quantized models and experimental results |
| dataset/ | Dataset acquisition and audit scripts |
| figures/ | Benchmark visualizations |
| pipeline.c | Feature extraction and Gaussian classification |
| engine.cc | Adaptive inference and TCN execution |
| window.c | Streaming sensor window management |
| stream.py | UART communication and sensor replay |
| bench.py | Benchmark analysis |
| build.sh | STM32 firmware build |
| host-build.sh | Host inference build |
| *_validation.csv | Hardware benchmark results |

## Documentation

- [Technical Report](REPORT.md)
- [STM32 Setup and Deployment](README-STM32.md)
- [External Dependencies](DEPENDENCIES.md)

## Dataset

PAMAP2 Physical Activity Monitoring Dataset.

Reiss, A. and Stricker, D. (2012).

DOI: 10.24432/C5NW2H

The complete raw dataset is available separately through the UCI Machine Learning Repository.

## Benchmark Notes

Hardware measurements were obtained through prerecorded sensor data replay on the physical STM32. CPU cycle savings are measured directly; electrical energy savings are not inferred from cycle counts.

## Author

Aditya Kumar
