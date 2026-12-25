# External Dependencies

## TensorFlow Lite Micro

Repository: https://github.com/tensorflow/tflite-micro

Pinned commit:
c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0

License: Apache-2.0

## FreeRTOS

The FreeRTOS kernel sources used by the STM32 firmware are
included under stm32/rtos/.

License: MIT

See stm32/rtos/LICENSE.md and the original source headers.

## FlatBuffers

Used by TensorFlow Lite Micro for model deserialization.
License: Apache-2.0.

## PAMAP2 Dataset

Reiss, A. and Stricker, D. (2012).
PAMAP2 Physical Activity Monitoring Dataset.

DOI: 10.24432/C5NW2H

The complete raw dataset is not included in this repository.

## License scope and local builds

The root MIT license applies to original project software and documentation only. Third-party code, data and models remain subject to their applicable terms. FreeRTOS copyright notices are retained in its source headers.

The ignored `deps/` bundle is not present in a fresh clone. `restore.sh` is a local restoration utility, not a dependency downloader. For firmware builds, supply the pinned TFLM source, FlatBuffers headers and matching host/Cortex-M4 static libraries at the paths required by `build.sh` and `host-build.sh`. The exact FlatBuffers revision and clean firmware build have not been independently verified. Benchmark analysis and native C tests do not require these dependencies.
