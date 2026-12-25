#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
m=${MICRO_ROOT:?Set MICRO_ROOT to the extracted TFLM source directory}
f=(-O3 -fno-math-errno -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -ffunction-sections -fdata-sections -Isrc -Istm32 -Istm32/rtos -Istm32/rtos/include)
for os in bare rtos;do for mode in 3 0 1 2;do for seed in 17 43;do
 d="build/$os-$seed-$mode";mkdir -p "$d";args=("${f[@]}");src=(src/pipeline.c src/window.c stm32/main.c stm32/startup.s)
 if [[ $os == rtos ]];then args+=(-DWITH_RTOS);src+=(stm32/rtos/{port,queue,tasks,list}.c);fi
 for s in "${src[@]}";do arm-none-eabi-gcc "${args[@]}" -c "$s" -o "$d/$(basename "$s").o";done
 model=adaptive_fallback;if [[ $mode == 1 ]];then model=full_tcn;fi
 for s in src/engine.cc src/generated/${model}_$seed.cc;do arm-none-eabi-g++ "${args[@]}" -DBOARD -DMODE=$mode -DTF_LITE_STATIC_MEMORY -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics -I"$m" -I"$m/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include" -c "$s" -o "$d/$(basename "$s").o";done
 arm-none-eabi-g++ "${args[@]}" -Tstm32/memory.ld -Wl,--gc-sections,-Map="$d/fw.map" --specs=nosys.specs --specs=nano.specs "$d/"*.o "$m/gen/cortex_m_generic_cortex-m4+fp_default_cmsis_nn_gcc/lib/libtensorflow-microlite.a" -lm -o "$d/fw.elf"
 arm-none-eabi-objcopy -O binary "$d/fw.elf" "$d/fw.bin";arm-none-eabi-objcopy -O ihex "$d/fw.elf" "$d/fw.hex";arm-none-eabi-size "$d/fw.elf" >"$d/size.txt"
done;done;done
