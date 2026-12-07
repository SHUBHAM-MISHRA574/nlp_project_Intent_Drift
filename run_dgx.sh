#!/usr/bin/env bash
set -e

echo "=== 1. Checking GPU ==="
nvidia-smi

echo "=== 2. Running Full Pipeline with DistilBERT Fine-Tuning on DGX ==="
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false

python3 -u run_all.py 2>&1 | tee dgx_training.log

echo "=== 3. Packaging Updated Results & Fine-Tuned Model ==="
if command -v zip >/dev/null 2>&1; then
    zip -r intent_drift_dgx_finetuned_results.zip mse2/ ese/ paper/ webapp/model/ dgx_training.log
else
    python3 -c "import zipfile, os; z=zipfile.ZipFile('intent_drift_dgx_finetuned_results.zip','w',zipfile.ZIP_DEFLATED); [z.write(os.path.join(r,f)) for p in ['mse2','ese','paper','webapp/model'] for r,_,fs in os.walk(p) for f in fs]; z.write('dgx_training.log'); z.close()"
fi
echo "Done! Download intent_drift_dgx_finetuned_results.zip to your local PC."
