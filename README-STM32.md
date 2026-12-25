# Run PAMAP2 inference on your NUCLEO-F446RE from VS Code

1. Extract this ZIP and open its folder in VS Code. Plug the ST-LINK USB connector into your computer with a data cable. Use the ST-LINK virtual COM port routed to PA2/PA3. Close other serial monitors. The default image is the adaptive seed 17 model.
2. Install OpenOCD with ST-LINK and STM32F4 scripts and put its executable on PATH. On Windows the ST-LINK USB/virtual COM driver must be available. Install Python dependencies in the same interpreter you use below.
3. From the terminal run:

```powershell
python -m pip install numpy pyserial
python -m serial.tools.list_ports
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "program build/bare-17-3/fw.elf verify reset exit"
python stream.py --port COM4 --realtime
```

Replace COM4 with the ST-LINK port from the listing. On Linux this is often /dev/ttyACM0. The .vscode tasks offer the same flash and sample replay operations. The included 4,000-row excerpt is from the real PAMAP2 protocol subject 105. It needs no additional download. After one complete 200-sample labeled window the script prints timestamp, predicted activity, ground truth, Gaussian margin and measured processing time, and saves results.csv. An implausible latency, no data, or an error reply warrants investigation. Board behavior has to be confirmed on physical hardware.

For the complete validation run use:

```powershell
python stream.py --port COM4 --records "C:/data/PAMAP2_Dataset/Protocol/subject105.dat" "C:/data/PAMAP2_Dataset/Protocol/subject107.dat" --csv adaptive.csv
```

Omit --realtime for stop-and-wait accelerated replay. Correct complete input should yield 5,011 predictions. The PC transmits the original 40 channel values including NaNs and handles benchmark bout segmentation; the board does the missing-value fill, maintains the circular buffer, extracts features, updates EMA state, routes and invokes the INT8 TCN, smooths probabilities and chooses labels. Training, sampling and confidence threshold are unchanged. The full raw recordings are separately available from UCI PAMAP2, DOI 10.24432/C5NW2H.

## Benchmark variants

Folder names are build/{bare,rtos}-{17,43}-{0,1,2,3}. Mode 0 always uses the cheap Gaussian. Mode 1 uses the full standalone TCN with four complete EMA rows. Mode 2 always computes every descriptor and then routes. Mode 3 defers expensive descriptors until needed and fills each expensive TCN input with its current value, as in training. Repeat the flash command with the relevant ELF and stream the identical recordings into separate CSV files. Use the same seed, clock and OS when comparing inference modes.

```sh
python -m pip install pandas scikit-learn
python bench.py --gaussian gaussian.csv --full full.csv --fullfeatures fullfeatures.csv --adaptive adaptive.csv
```

Firmware uses 16 MHz HSI (reset clock), 460800 baud 8N1 nominal, and DWT cycle counting. The UART divider gives 457143 baud. Packets carry 2 sync bytes, a type byte, 4-byte sequence, 8-byte timestamp, 160 bytes of float32 data and a 4-byte CRC32, all little endian. RX needs 179,000 bits/s at 100 Hz, plus resets. Replies travel in the other direction. A means acknowledged, P means prediction, R means ready, E means unexpected sequence/type, C means bad CRC and F means inference failure. The stream stops on errors. USB-UART round trip includes PC scheduling. Time from first sample to first complete window is two seconds; the hop is one second. Per-window processing excludes waiting for samples.

## Memory, timing and power

Each build has its ELF, HEX, BIN, linker MAP and size table. MCU RAM includes ring buffer, classifier state, 12 KiB reserved tensor arena (adaptive and full builds), and static FreeRTOS queues/task stacks where applicable. At the debugger inspect stack_gap (unused gap measured from end of BSS using stack painting), infer_stack_words and report_stack_words (free stack in 4-byte words), missed_hops, rx_errors and uart_tx_cycles. Static SRAM = data+bss. Add main stack usage (_estack - _ebss - stack_gap) to static SRAM for an observed total. Task stacks and arena are already in BSS. These measures require a complete physical replay. Bare-metal polls RX; RTOS uses an RX interrupt, static byte queue, inference task and lower-priority reporting task. TX polls the USART. The package lacks a validated whole-CPU utilisation measurement. Inference duty over a one-second hop is distinct from total CPU load.

PB0 goes high across classification. Measure both board configurations on the same rail, clock, windows and supply using a calibrated current/voltage instrument synchronized to PB0. Integrate instantaneous voltage times current during each pulse for inference energy. Also integrate the whole real-time run including waiting and UART. Record which rail is measured, whether ST-LINK is included, acquisition settings and idle power. Report 1 minus adaptive/full energy. No hardware latency, physical peak RAM, or energy reduction is claimed.
