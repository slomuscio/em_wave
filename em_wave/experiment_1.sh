#!/usr/bin/env bash
for size in 128 256 512 1024 2048
do
    for run in 1 2 3
    do
        echo "Grid: ${size}x${size}, Run: ${run}"
        ./run.sh $size 1000 16 16 --csv
    done
done