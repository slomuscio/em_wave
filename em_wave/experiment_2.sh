#!/usr/bin/env bash
for config in "8 8" "16 16" "32 8" "32 16"
do
    for run in 1 2 3
    do
        ./run.sh 512 1000 $config --csv
    done
done