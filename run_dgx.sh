#!/usr/bin/env bash
set -e

echo "=== 1. Checking GPU ==="
nvidia-smi

echo "=== 2. Running Full Pipeline with DistilBERT Fine-Tuning on DGX ==="
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false

python3 -u run_all.py 2>&1 | tee dgx_training.log

echo "=== 3. Packaging Updated Results & Fine-Tuned Model ==="
zip -r intent_drift_dgx_finetuned_results.zip mse2/ ese/ paper/ webapp/model/ dgx_training.log
echo "Done! Download intent_drift_dgx_finetuned_results.zip to your local PC."
