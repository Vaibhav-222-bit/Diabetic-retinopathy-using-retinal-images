#!/bin/bash
cd /home/katur/projects/DR_Project
source .venv/bin/activate
echo "Starting RMT-T v2 training at $(date)"
echo "==========================================="
python src/train_rmt_t_v2.py 2>&1
echo "==========================================="
echo "Training finished at $(date)"

