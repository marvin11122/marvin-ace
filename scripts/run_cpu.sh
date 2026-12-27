#!/usr/bin/env sh
set -eu
cmake -S . -B build -DACE_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/ace_bench "${1:-200000}" "${2:-0.90}" "${3:-1e-5}" "${4:-256}"
