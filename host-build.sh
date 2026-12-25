#!/bin/bash
set -eu
m=${MICRO_ROOT:?}
cc -O3 -fno-math-errno -c pipeline.c -o host_pipeline.o
for seed in 17 43;do
 g++ -O3 -fno-math-errno -DTF_LITE_STATIC_MEMORY -std=c++17 -I"$m" -I"$m/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include" engine.cc replay.cc adaptive_fallback_$seed.cc host_pipeline.o "$m/gen/linux_x86_64_default_gcc/lib/libtensorflow-microlite.a" -lm -o replay_$seed
done
