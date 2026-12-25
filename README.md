# Resource-Aware Adaptive Inference for TinyML Wearable Systems

**Embedded AI | TinyML | STM32 | C/C++ | TensorFlow Lite Micro | INT8 Quantization**

A human activity recognition system deployed on STM32F446RE that combines Gaussian prototype classification with an INT8 TCN-48, confidence-based routing and deferred feature extraction.

**[Read the Full Technical Report →](REPORT.md)**

## Key Results

| Metric | Result |
|---|---:|
| Hardware validation accuracy | **92.84%** |
| Inference CPU cycle reduction | **54.95%** |
| Net cycle reduction including buffering | 51.63% |
| Feature extraction cycle reduction | 48.58% |
| Neural network execution reduction | 74.62% |
| Early-exit accuracy | 95.96% |
| Mean inference latency | 4.843 ms |
| Median inference latency | 2.269 ms |
| Combined classifier storage | 57.53 KiB |
| Prediction agreement with full-feature hybrid | 100% |

Reductions are relative to the standalone TCN. Measurements use 5,011 subject-independent validation windows replayed on the physical MCU at 180 MHz.

Read full Technical Report here : [Technical Report](REPORT.md)

## System Architecture

![Architecture](figures/architecture.svg)

## Hardware Benchmark

| Configuration | Accuracy | Mean latency | Mean CPU cycles |
|---|---:|---:|---:|
| Gaussian | 88.57% | 2.291 ms | 412,396 |
| Standalone TCN | 93.89% | 10.752 ms | 1,935,428 |
| Full-feature hybrid | 92.84% | 8.161 ms | 1,468,975 |
| Adaptive hybrid | **92.84%** | **4.843 ms** | **871,816** |

![Accuracy and latency](figures/accuracy_latency.svg)

![CPU cycle breakdown](figures/cpu_cycle_breakdown.svg)

Deferred extraction reduces cycles by a further 40.65% compared with full-feature hybrid routing, with identical predictions and confidence margins.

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
- Root C/C++ files: feature extraction, inference engine and window buffering.

## Evaluation scope

The adaptive system improves average latency but increases P95 latency from 10.841 to 12.452 ms. Sitting-to-standing confusion remains a weakness (117 of 388 sitting windows). Electrical energy savings have not been measured.

**[Full technical report](REPORT.md)** · [STM32 setup](README-STM32.md) · [Dependencies](DEPENDENCIES.md) · [License](LICENSE)

## Author

Aditya Kumar — Embedded Systems | Embedded AI | TinyML | Edge Computing
