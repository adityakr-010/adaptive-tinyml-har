# PAMAP2 Adaptive TinyML on STM32F446RE (180 MHz Optimised)

## Overview & Numerical Correctness (Phase 1)

Replaying `sample/subject105_excerpt.dat` (4,000 rows, 39 windows at 100 Hz, 200-sample window / 100-sample hop) through the original Python reference (`models/pipeline_source_excerpts.py`) and the C/TFLM firmware produces **100% identical** margins, routing decisions, and predictions:
- **Windows 0–7** (`106.49 s – 113.49 s`): Gaussian margins `104..65` (≥ 41) route to the Gaussian classifier (`3` = standing).
- **Windows 8–10** (`114.49 s – 116.49 s`): Gaussian margins `23, 22, 23` (< 41) trigger the INT8 TCN fallback; the Bayesian smoother (`alpha = 0.9`) holds class `3` across the transition.
- **Windows 11–38** (`117.49 s – 144.49 s`): Gaussian margins `49..60` (≥ 41) predict `1` (`lying`), matching ground truth across all 28 remaining windows.

## Clock & UART Configuration (Phase 2)

`stm32/main.c` configures the STM32F446RE to **180 MHz** from the 16 MHz HSI oscillator:
- **Voltage scaling & Over-drive**: `PWR_CR.VOS = 3` (Scale 1), `ODEN = 1` → `ODRDY`, `ODSWEN = 1` → `ODSWRDY`.
- **PLL**: `PLLM = 8` (2 MHz VCO input), `PLLN = 180` (360 MHz VCO), `PLLP = 2` (180 MHz SYSCLK), `PLLQ = 8` (45 MHz).
- **Flash**: `FLASH_ACR = 0x705` (5 wait states, prefetch, I-cache, and D-cache enabled).
- **Bus clocks**: `HCLK = 180 MHz` (`/1`), `PCLK1 = 45 MHz` (`/4`), `PCLK2 = 90 MHz` (`/2`).
- **USART2**: `BRR = 98` at `PCLK1 = 45 MHz` → **459,184 baud** (`-0.35%` error vs 460,800 nominal).
- **Boot & DWT**: On boot, firmware transmits `R,<arena_bytes>,<sysclk_hz>` (e.g. `R,8400,180000000`). `stream.py` auto-detects `sysclk_hz` and converts DWT cycles (`CY`) to milliseconds (`cycles / (sysclk_hz / 1000)`).

## Optimisations Applied (Phases 3 & 4)

The original ~19.4M `deferred_cycles` bottleneck came from:
1. **Naive $O(N^2)$ DFT in software `double` precision** (135,000+ inner iterations of `__aeabi_d*` software emulation + `% 200` indexing). Replaced by a **200-point mixed-radix Real FFT (`200 = 2 × 4 × 5 × 5`)** in single-precision hardware `float`.
2. **Duplicate waveform, gravity, mean, and variance computations** between cheap (`stages[0]`) and deferred (`stages[2]`) passes. Shared via `fcache`.
3. **Full 200-sample `sqrtf` recomputation per hop**. Replaced by an **incremental 100-sample half-window cache** (`acc_norm`, `gyr_norm`, `acc_sum`, `hr_sum`, `temp_sum`) with zero per-sample overhead in `push_sample()`.
4. **`qsort` function-pointer overhead** for quantiles. Replaced by inline **Shell sort** on a static scratch buffer (reducing stack usage from 1,832 B to < 256 B).
5. **Ring-buffer `% 200` indexing** and `double` arithmetic in `route()`. Replaced by two-span linear pointer loops and single-precision `float`.
6. **Compiler flags**: `-O3 -fno-math-errno` (enabling hardware `vsqrt.f32` instructions).

## Building Firmware (ARM & Host)

> **Note:** Pre-built binaries under `build/` from the original archive must be rebuilt locally with GNU Arm Embedded (`arm-none-eabi-gcc`) to include the 180 MHz and `pipeline.c` optimisations before flashing to hardware.

On Linux/WSL/macOS with `arm-none-eabi-gcc` on `PATH`:
```sh
export MICRO_ROOT="$PWD/local-tflm"
./restore.sh
./build.sh
./host-build.sh
```

## Flashing & Benchmarking on Physical STM32F446RE (Phase 5)

Flash any of the four modes (`0`: Gaussian-only, `1`: Full TCN, `2`: Full-features + routing, `3`: Adaptive deferred) using OpenOCD:
```powershell
# Mode 3 — Adaptive deferred (default)
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "program build/bare-17-3/fw.elf verify reset exit"
python stream.py --port COM21 --csv adaptive.csv

# Mode 0 — Gaussian-only
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "program build/bare-17-0/fw.elf verify reset exit"
python stream.py --port COM21 --csv gaussian.csv

# Mode 1 — Standalone Full TCN
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "program build/bare-17-1/fw.elf verify reset exit"
python stream.py --port COM21 --csv full.csv

# Mode 2 — Full features + routing
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "program build/bare-17-2/fw.elf verify reset exit"
python stream.py --port COM21 --csv fullfeatures.csv
```

Compare all four modes (including net adaptive cycle savings accounting for continuous `buffer_cycles` maintenance):
```sh
python bench.py --gaussian gaussian.csv --full full.csv --fullfeatures fullfeatures.csv --adaptive adaptive.csv
```

Verify Python reference equivalence & host profiling:
```sh
python test_window.c   # or ./test_window
python test_golden.py
python profile_pipeline.py
```
