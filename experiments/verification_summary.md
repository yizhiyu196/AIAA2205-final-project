# Verification & Reproduction Audit Summary

Generated after full end-to-end retraining (`--mode full`, `reproduction/run-7p2sbril` / archived logs in `experiments/reproduction_full_seed42/`) and comprehensive offline evaluation (`code/verify_reproducibility.py`).

## 1. Environment
- **Python**: `3.10.18` (Conda `torch`)
- **PyTorch / torchvision / transformers**: `2.14.1+cu130` / `0.29.1+cu130` / `4.51.3`
- **GPU / Precision**: `NVIDIA GeForce RTX 5070 Laptop GPU` (8 GB VRAM, `cuda_bfloat16_autocast` during training & default GPU inference; `float32` on CPU)

## 2. Historical CSV Re-Scoring (Official `all-MiniLM-L6-v2` Protocol)
| Prediction CSV | Rows | MiniLM Cos (CUDA) | MiniLM Cos (CPU) | CIDEr-D | BLEU-4 | ROUGE-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Validation_Predictions_Example.csv` | 2,500 | 0.512660 | 0.512660 | 0.7063 | 0.1117 | 0.4166 |
| `experiments/final_val_predictions.csv` | 2,500 | 0.709080 | 0.709080 | 3.3024 | 0.4300 | 0.6437 |
| `exp07b_stage3_dino_small_280_d512_L6/val_predictions.csv` | 2,500 | 0.699468 | 0.699468 | 3.1265 | 0.4156 | 0.6321 |
| `exp07d_stage3_dino_small_336_d384/val_predictions.csv` | 2,500 | 0.697690 | 0.697690 | 3.0582 | 0.4113 | 0.6301 |
| `exp07a_stage3_dino_base_280_d320/val_predictions.csv` | 2,500 | 0.704976 | 0.704976 | 3.0885 | 0.4143 | 0.6326 |
| `exp08a_scst_dino_base/val_predictions.csv` | 2,500 | 0.701828 | 0.701828 | 3.0885 | 0.4133 | 0.6324 |
| `reproduction_full_seed42/validation_predictions.csv` | 2,500 | 0.708761 | 0.708761 | 3.3072 | 0.4301 | 0.6427 |

Note: `Computing_Text_Similarity.ipynb` contains a stale saved cell output (`0.583020`), whereas executing the notebook cells unchanged on `Validation_Predictions_Example.csv` yields `0.512660` (`0.51265997`).

## 3. Fresh Raw-Image Validation Evaluation (`HF_HUB_OFFLINE=1`)

### 3.1 Historical Checkpoints (`batch_size=32`, CUDA `bfloat16`)
- **`exp05d` zero-shot @ 336px** (`Beam-3, lp=0.7`): MiniLM `0.693802`, CIDEr-D `3.0320`, BLEU-4 `0.4076`, ROUGE-L `0.6278` (at `bs=64`: `0.693721`, CIDEr-D `3.0303`).
- **`exp07b` (`280px, d=512, L=6`)**: `Beam-3 (lp=0.7)` = `0.699451` (CIDEr `3.1302`), `Beam-5+TTA (lp=0.7)` = `0.699653` (CIDEr `3.1208`), `Final Preset (B8+LP0.5+TTA+MBR)` = `0.700679` (CIDEr `3.1405`).
- **`exp07d` (`336px, d=384, L=4`)**: `Beam-3 (lp=0.7)` = `0.698351` (CIDEr `3.0685`), `Beam-5+TTA (lp=0.7)` = `0.698424` (CIDEr `3.0846`), `Final Preset` = `0.697755` (CIDEr `3.0748`).
- **Pre-export vs Post-export (`model/final_model.pt`)**: `2,500 / 2,500` exact caption match (`0.708857` at `bs=32`; `2,500 / 2,500` exact match with historical `final_val_predictions.csv` at `bs=64`, `0.709080`).

### 3.2 Precision, Batch Size, and Device Sensitivity on `model/final_model.pt`
| Eval Setting | Val MiniLM Cos | CIDEr-D | BLEU-4 | ROUGE-L | Exact Match vs Hist (`2,500`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CUDA `bfloat16` (`bs=64`) | **0.709080** | **3.3024** | **0.4300** | **0.6437** | **2,500 / 2,500** | Matches original decode batch size |
| CUDA `bfloat16` (`bs=32`) | 0.708857 | 3.2991 | 0.4298 | 0.6433 | 2,483 / 2,500 | 17 batch-tiling tie-break flips |
| CUDA `float16` (`bs=32`) | 0.708520 | 3.2985 | 0.4301 | 0.6433 | 2,413 / 2,500 | 84 diffs vs `cuda_bf16 (bs=32)` |
| CUDA `float32` (`bs=32`) | 0.708448 | 3.2967 | 0.4298 | 0.6430 | 2,414 / 2,500 | 83 diffs vs `cuda_bf16 (bs=32)` |
| CPU `float32` (200-sample subset) | — | — | — | — | **200 / 200** vs `cuda_fp32`, **195 / 200** vs `cuda_bf16` | Pure device float32 matches CUDA float32 |

## 4. Full End-to-End Two-Branch Retraining (`--mode full`, `seed=42`, `batch_size=32`)
- **`exp06d` (Stage 2, 280px, `d=512, L=6, lr=3e-4, wd=0.05, drop=0.25/0.10, 20 ep`)**: Best Greedy `0.690125`, Beam-5 `0.694673`.
- **`exp05d` (Stage 2, 280px, `d=384, L=4, lr=4e-4, wd=0.04, drop=0.22/0.08, 22 ep`)**: Best Greedy `0.682996`, Beam-5 `0.689202`.
- **`exp07b` (Stage 3, 280px, 10 ep, `32x2, lr=6e-5/1.5e-5`)**: Init Beam-3 `0.69458`; Best FP32-EMA Beam-3 `0.699899`; FP16-reload Beam-3 `0.69844` (isolated eval `0.698621`), Beam-5+TTA `0.700578`, Final Preset `0.700181`.
- **`exp07d` (Stage 3, 336px, reconstructed 8 ep, `24x2, lr=5e-5/1.2e-5`)**: Init zero-shot 336 Beam-3 `0.693711`; Best FP32-EMA Beam-3 `0.696966`; FP16-reload Beam-3 `0.696646` (isolated eval `0.696774`), Beam-5+TTA `0.697432`, Final Preset `0.699429`.
- **Retrained Ensemble (`0.55 / 0.45`, `167,983,563` bytes)**: Pre/post-export parity `64/64`; Validation MiniLM Cosine **`0.708761`** (`CIDEr-D=3.3072`, `BLEU-4=0.4301`, `ROUGE-L=0.6427`; `2,026 / 2,500` exact caption matches vs historical `final_val_predictions.csv`).
- **Model Selection Decision**: Because the historical `model/final_model.pt` (`0.709080` at `bs=64`, `0.708857` at `bs=32`) outperforms the retrained model (`0.708761`), the historical `model/final_model.pt` is preserved as the final submission model while the retrained model and logs are retained in `reproduction/run-7p2sbril/` and `experiments/reproduction_full_seed42/`.

## 5. Final Test Set Predictions (`test_predictions.csv`)
- Generated strictly offline from `model/final_model.pt` via `code/train_and_predict.py --mode predict --batch-size 64`.
- **Schema & Integrity**: `2,625` rows, columns `["image_id", "description"]`, exact sorted `test_00001`..`test_02625`, `0` duplicates, `0` NaN/blank rows, `0` special tokens (`<unk>`, `<pad>`, `<bos>`, `<eos>`).
- **Statistics**: `2,306` unique captions, mean length `10.0156` words (range `4`–`21`).
- **Consistency**: `2,625 / 2,625` byte-identical to `reproduction/historical_backups/test_predictions.csv` (`2,103 / 2,625` exact matches with the independently retrained `run-7p2sbril/test_predictions.csv`).
