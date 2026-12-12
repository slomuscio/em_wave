#!/usr/bin/env bash
set -e
# Build if needed, or run ./build.sh explicitly after changing source files
if [[ ! -x ./fdtd_cuda ]]; then
    ./build.sh
fi
./fdtd_cuda "$@"