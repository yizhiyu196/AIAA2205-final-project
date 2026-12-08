# Experimental Log & Performance Summary (`AIAA2205Project`)

All experiments strictly respect the project data split and model rules:
- Training & tokenization/vocabulary/IDF fitting used **only** `Training/` (12,000 images) and `Training_Labels.csv`.
- Evaluation & model selection used **Validation** (`Validation/` + `Validation_Labels.csv`, 2,500 images) with the frozen `all-MiniLM-L6-v2` mean cosine similarity metric (`MiniLMSimilarityEvaluator`) plus training-IDF n-gram diagnostics (`CorpusTextMetrics`).
- Test images (`Test/`, 2,625 images) were used only for final offline inference (`test_predictions.csv`, never for tuning).

## 1. Contextual & Stage-1 Text Decoder Baselines

| Benchmark | Description | Val MiniLM Cos | CIDEr-D | BLEU-4 | ROUGE-L |
|---|---|---:|---:|---:|---:|
| `Exp0_Const` | Constant most-frequent train caption (`"a closeup of a cat's face."`) | 0.115586 | 0.0484 | 0.0124 | 0.2370 |
| `Exp0_ResNet50_1NN` | Frozen ResNet-50 1-NN training caption retrieval | 0.476921 | 1.2882 | 0.1941 | 0.4362 |
| `Exp0_ExampleCSV` | Provided `Validation_Predictions_Example.csv` | 0.512660 | 0.7063 | 0.1117 | 0.4166 |

Stage-1 Standalone Text Decoder LM (`CustomTransformerDecoder`, `SwiGLU+RoPE`, 25 epochs on `Training_Labels.csv`):
- `d=320, L=4, H=5`: Val PPL = `4.75` (`model/text_decoder_pretrained_d320.pt`)
- `d=384, L=4, H=6`: Val PPL = `4.80` (`model/text_decoder_pretrained.pt`)
- `d=512, L=6, H=8`: Val PPL = `4.85` (`model/text_decoder_pretrained_d512.pt`)

## 2. Stage-2 Architecture, Tokenizer, Decoder & Backbone Ablations (Frozen Vision Encoders)

Hyperparameter regimes across Stage 2 (batch size `128`, label smoothing `0.1`, except `0.0` in `exp01`–`exp02`):
- `exp01`–`exp03c` (30 ep): `wd=0.02`, `dropout=0.15`, `drop_path=0.05` (`lr=5e-4`, `ema=0.0` in `exp01`; `lr=4e-4`, `ema=0.0` in `exp02`; `ema=0.998` in `exp03`).
- `exp04a`–`exp06c` (20–26 ep, incl. `exp05d`): `lr=4e-4`, `wd=0.04`, `dropout=0.22`, `drop_path=0.08`, `ema=0.985`.
- `exp06d` (20 ep, `d=512, L=6`): `lr=3e-4`, `wd=0.05`, `dropout=0.25`, `drop_path=0.10`, `ema=0.985`.

| Experiment | Vision Encoder(s) | Fusion / Decoder | Tokenizer (V) | Decode | Val MiniLM Cos | CIDEr-D | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---:|---:|---:|---:|
| `exp01` | ResNet-50 @ 224 | Single / 2L-Bahdanau LSTM | Word mf=2 (1421) | Beam-5 | 0.570104 | 1.9172 | 0.2778 | 0.5278 |
| `exp02` | ResNet-50 @ 224 | Single / Vanilla TF (`d=384,L=4`) | Word mf=2 (1421) | Beam-5 | 0.579433 | 2.0536 | 0.2906 | 0.5328 |
| `exp03a` | ConvNeXt-T @ 224 | Single / SwiGLU+RoPE (EMA 0.998) | Word mf=2 (1421) | Beam-5 | 0.580369 | 2.1518 | 0.3053 | 0.5401 |
| `exp03b` | ConvNeXt-T @ 224 | Single / SwiGLU+RoPE (EMA 0.998) | Word mf=1 (2095) | Beam-5 | 0.583492 | 2.1806 | 0.3028 | 0.5398 |
| `exp03c` | ConvNeXt-T @ 224 | Single / SwiGLU+RoPE (EMA 0.998) | BPE (2048) | Beam-5 | 0.577958 | 2.0921 | 0.2979 | 0.5334 |
| `exp04a` | ConvNeXt-T @ 224 | Vanilla TF (EMA 0.985, wd 0.04) | Word mf=1 (2095) | Beam-5 | 0.600815 | 2.2623 | 0.3180 | 0.5556 |
| `exp04b` | ConvNeXt-T @ 224 | SwiGLU+RoPE + Gated Cross-Attn | Word mf=1 (2095) | Beam-5 | 0.579461 | 2.0804 | 0.2948 | 0.5344 |
| `exp04c` | ConvNeXt-T @ 224 | SwiGLU+RoPE + Gated + LM-Init | Word mf=1 (2095) | Beam-5 | 0.575169 | 2.1186 | 0.3016 | 0.5335 |
| `exp04d` | ConvNeXt-T @ 224 | **SwiGLU+RoPE Un-Gated** | Word mf=1 (2095) | Beam-5 | **0.605631** | 2.3130 | 0.3237 | 0.5586 |
| `exp04e` | ConvNeXt-T @ 224 | SwiGLU+RoPE Un-Gated + LM-Init | Word mf=1 (2095) | Beam-5 | 0.593020 | 2.3012 | 0.3213 | 0.5500 |
| `exp05a` | ConvNeXt-T @ 288 | Vanilla TF (EMA 0.985) | Word mf=1 (2095) | Beam-5 | 0.608337 | 2.3423 | 0.3233 | 0.5587 |
| `exp05b` | SwinV2-T @ 256 | Vanilla TF (EMA 0.985) | Word mf=1 (2095) | Beam-5 | 0.609970 | 2.3813 | 0.3257 | 0.5625 |
| `exp05c` | DINOv2-Small-Reg @ 224 | SwiGLU+RoPE Un-Gated (`d=384,L=4`) | Word mf=1 (2095) | Beam-5 | 0.683575 | 2.9455 | 0.3962 | 0.6199 |
| `exp05d` | DINOv2-Small-Reg @ 280 | SwiGLU+RoPE Un-Gated (`d=384,L=4`) | Word mf=1 (2095) | Beam-5 | 0.689601 | 3.0440 | 0.4055 | 0.6270 |
| `exp05e` | DINOv2-Base-Reg @ 280 | SwiGLU+RoPE Un-Gated (`d=320,L=4`) | Word mf=1 (2095) | Beam-5 | **0.697591** | 3.0181 | 0.4059 | 0.6284 |
| `exp06a` | DINOv2-S@280 + ConvNeXt@288 | Concat Dual (`d=384,L=4`) | Word mf=1 (2095) | Beam-5 | 0.674481 | 2.7849 | 0.3817 | 0.6065 |
| `exp06b` | DINOv2-S@280 + ConvNeXt@288 | Gated Spatial Dual (`d=384,L=4`) | Word mf=1 (2095) | Beam-5 | 0.676167 | 2.8750 | 0.3890 | 0.6151 |
| `exp06c` | DINOv2-S@280 + SwinV2@256 | Gated Spatial Dual (`d=384,L=4`) | Word mf=1 (2095) | Beam-5 | 0.675263 | 2.8935 | 0.3901 | 0.6122 |
| `exp06d` | DINOv2-Small-Reg @ 280 | SwiGLU+RoPE Un-Gated (`d=512,L=6`) | Word mf=1 (2095) | Beam-5 | 0.693780 | 3.0537 | 0.4074 | 0.6269 |

Zero-shot `exp05d` evaluation at `336x336` (`Beam-3, lp=0.7`) prior to Stage-3 fine-tuning: `0.693721` (`bs=64`, CIDEr-D `3.0303`) / `0.693802` (`bs=32`, CIDEr-D `3.0320`).

## 3. Stage-3 End-to-End Fine-Tuning, Stage-4 SCST, and Final Ensemble

| Experiment | Stage / Method | Checkpoint Size (MB) | Decode | Val MiniLM Cos | CIDEr-D | BLEU-4 | ROUGE-L |
|---|---|---:|---|---:|---:|---:|---:|
| `exp07a` | Stage-3 E2E DINOv2-Base@280 (`d=320,L=4`) | 191.61 | Beam-3 (`lp=0.3` / `lp=0.7`) | **0.705205** / 0.704976 | 3.0765 / 3.0885 | 0.4124 / 0.4143 | 0.6325 / 0.6326 |
| `exp07b` | Stage-3 E2E DINOv2-Small@280 (`d=512,L=6`) | 101.66 | Beam-5+TTA | 0.699560 | 3.1213 | 0.4148 | 0.6317 |
| `exp07c` | Stage-3 E2E SwinV2-Tiny@256 (`d=384,L=4`) | 79.97 | Beam-5+TTA | 0.624513 | 2.5227 | 0.3429 | 0.5731 |
| `exp07d` | Stage-3 E2E DINOv2-Small@336 (`d=384,L=4`) | 68.10 | Beam-3 (`lp=0.7`) / Beam-5+TTA | 0.697690 / 0.698404 | 3.0582 / 3.0841 | 0.4113 / 0.4114 | 0.6301 / 0.6310 |
| `exp08a` | Stage-4 SCST on `exp07a` (rejected) | 191.61 | Beam-3 (`lp=0.7`) | 0.701828 | 3.0885 | 0.4133 | 0.6324 |
| `exp08b` | Stage-4 SCST on `exp07b` (rejected) | 101.66 | Beam-3 (`lp=0.7`) | 0.697884 | 3.0850 | 0.4122 | 0.6286 |
| `ens_b_c` | Ensemble(`exp07b` + `exp07c`, 0.82/0.18) | 181.63 | Beam-5+TTA (`lp=0.3`) | 0.701827 | 3.1555 | 0.4135 | 0.6346 |
| **`Final`** | **Multi-Res Ensemble(`exp07b@280` + `exp07d@336`, 0.55/0.45)** | **167.98** | **Beam-8+LP0.5+TTA+MBR** | **0.709080** | **3.3024** | **0.4300** | **0.6437** |

## 4. Reproduction, Precision/Device Audit & Retraining (`2026-12-08`)

Full audit logs are recorded in `experiments/verification_report.json`, `experiments/verification_summary.md`, and `experiments/reproduction_full_seed42/`:
- **Offline raw-image verification of `model/final_model.pt`**: CUDA `bfloat16` (`--batch-size 64`) reproduces `0.709080` (`2,500 / 2,500` exact match with `experiments/final_val_predictions.csv`); at `--batch-size 32`, `cuda_bf16` = `0.708857` (`2,483 / 2,500`), `cuda_fp16` = `0.708520` (`2,413 / 2,500`), `cuda_fp32` = `0.708448` (`2,414 / 2,500`), and 200-image CPU `float32` matches `cuda_fp32` `200 / 200` and `cuda_bf16` `195 / 200`. Pre-export vs post-export parity is `2,500 / 2,500`.
- **Full `--mode full` retraining (`seed=42`, reconstructed `exp07d` 8-epoch schedule)**: Retrained `exp07b` (`0.699899` B3 FP32-EMA / `0.698621` B3 FP16 reload) + `exp07d` (`0.696966` B3 FP32-EMA / `0.696774` B3 FP16 reload) ensemble reaches **`0.708761`** (`CIDEr-D=3.3072`, `BLEU-4=0.4301`, `ROUGE-L=0.6427`). The stronger historical `model/final_model.pt` (`0.709080`) is retained for final test inference (`test_predictions.csv`, `2,625` rows, `2,306` unique captions, byte-identical to historical).
