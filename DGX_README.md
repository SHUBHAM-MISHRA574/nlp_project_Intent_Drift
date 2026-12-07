# DGX Fine-Tuning Package (DistilBERT + Full Pipeline)

All classical baselines, evaluation tables, LaTeX paper scripts, and web app export logic are already configured in `run_all.py`.

## What was updated for your college DGX:
1. `RUN_TRANSFORMER = True` & `FAST_MODE = False` (Cell 35): Trains DistilBERT (`distilbert-base-uncased`) on the full training set using CUDA mixed precision (`fp16`).
2. `RUN_SWEEP = True` (Cell 50): Runs the transformer learning-rate/architecture sweep on the DGX GPU.
3. `EXPORT_TRANSFORMER = True` (Cell 82): Automatically saves `webapp/model/transformer.pt`, `webapp/model/tokenizer/`, and updates `webapp/model/config.json` to `"backend": "transformer"`.
4. All `mse2/*.csv`, `ese/*.csv`, plots (`*.png`), and `paper/*.tex` (`macros.tex`, `tab_classifier.tex`, `tab_master.tex`, etc.) automatically regenerate with your fine-tuned DistilBERT metrics.

## How to run on DGX:
```bash
bash run_dgx.sh
```
