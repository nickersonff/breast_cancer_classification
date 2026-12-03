#!/usr/bin/env bash
#SBATCH --time=01-00:00:00
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=256000
#SBATCH --output=out_local_train-h200.txt

export PYTHONPATH="${PYTHONPATH}:${PWD}/src:${PWD}/src/pt"

python3 ./main.py

