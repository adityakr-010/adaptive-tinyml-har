#!/bin/bash
set -eu
m=${MICRO_ROOT:?set MICRO_ROOT to an empty folder}
test -f deps/micro.tar.gz || { echo "Local dependency bundle missing; see DEPENDENCIES.md" >&2; exit 1; }
mkdir -p "$m";tar xf deps/micro.tar.gz --strip-components=1 -C "$m"
p="$m/tensorflow/lite/micro/tools/make/downloads/flatbuffers";mkdir -p "$p";cp -r deps/flatbuffers-include "$p/include"
for row in 'host linux_x86_64_default_gcc' 'm4 cortex_m_generic_cortex-m4+fp_default_cmsis_nn_gcc';do read -r a d <<< "$row";mkdir -p "$m/gen/$d/lib";cp deps/$a.a "$m/gen/$d/lib/libtensorflow-microlite.a";done
