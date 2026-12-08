# AIAA 2205 Image Captioning — Source Code

This directory contains the complete, modular implementation for training, validating, auditing, and running offline test inference for our image captioning system.

## Environment Setup

Run the commands from either the extracted `Group_61/` submission directory or the repository root (`AIAA2205Project/`). Our verified GPU training and evaluation environment uses the local Conda `torch` environment:
- **OS / Python**: Windows 11, Python `3.10.18`
- **Core Packages**: PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130`, transformers `4.51.3`, tokenizers, pandas, numpy, pillow, matplotlib, pypdf (`code/requirements.txt`)
- **GPU / Precision**: NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM) using `cuda` `bfloat16` autocast during training and default GPU inference, and `float32` on CPU.

```bash
conda activate torch
python -m pip install -r code/requirements.txt
```

For CPU-only replay, `train_and_predict.py` automatically falls back to `float32` on CPU (use `--batch-size 8` if memory is constrained). Device kernels, floating-point precision (`bfloat16` vs `float16` vs `float32`), and batch tiling (`64` vs `32`) can alter tie-breaking on boundary beam/MBR candidates.

## File Overview

- `ssl_fix.py`: Configures `certifi` CA bundle for PyTorch Hub / HuggingFace downloads on Windows.
- `tokenizer.py`: From-scratch `WordTokenizer` (`min_freq=1` or `2`) and `BPETokenizer` (`vocab_size=2048`) fitted strictly on `Training_Labels.csv`.
- `metrics.py`:
  - `MiniLMSimilarityEvaluator`: Official frozen `all-MiniLM-L6-v2` mean cosine similarity evaluator matching rows by `image_id`.
  - `CorpusTextMetrics`: Pure training-IDF BLEU-1/4, ROUGE-L, CIDEr-D, and TF-IDF cosine evaluator (also used for MBR reranking and Stage-4 SCST ablations without touching `all-MiniLM-L6-v2`).
- `encoders.py`: Pure-vision pretrained image encoder wrappers (`resnet50`, `convnext_tiny`, `swin_v2_t`, `dinov2_small_reg`, `dinov2_base_reg`, and `DualVisionEncoder`) with embedded `hf_config_dict` for 100% offline reconstruction.
- `fusion.py`: Visual feature projection and multi-stream fusion (`SingleStreamSpatialFusion`, `ConcatDualStreamFusion`, `SpatiallyAlignedGatedDualFusion`).
- `decoders.py`: From-scratch text decoders (`BahdanauAttentionLSTMDecoder` and `CustomTransformerDecoder` supporting `SwiGLU`, `RoPE`, `RMSNorm`, and optional cross-attention gating).
- `dataset.py`: `RawImageCaptionDataset` (caption-safe horizontal flip, mild brightness/contrast jitter, bicubic resizing), `CachedFeatureDataset`, and `TextOnlyDataset`.
- `model.py`: `ImageCaptioningSystem`, `EnsembleCaptioningSystem`, vectorized Greedy / Beam Search / TTA-HFlip / MBR decoding, and `< 200 MB` FP16 self-contained checkpoint export/load (`export_final_checkpoint`, `load_final_checkpoint`).
- `train_text_decoder.py`: Stage-1 standalone autoregressive language model pretraining on `Training_Labels.csv`.
- `cache_features.py`: Pre-extracts frozen vision features (`orig` & `hflip`) for rapid Stage-2 ablations.
- `train.py`: Unified training script for Stage 2 (frozen features), Stage 3 (end-to-end partial backbone fine-tuning), and Stage 4 (mixed XE + SCST), saving full environment/hyperparameter `config.json` and per-epoch `history.json`.
- `decode_search.py`: Systematic decoding sweep (Greedy, Beam Search, Length Penalty, TTA-HFlip, MBR, Ensemble) and checkpoint export.
- `train_and_predict.py`: Reproducible CLI entrypoint for offline test inference (`--mode predict`), validation verification (`--mode verify-val`), and end-to-end two-branch training (`--mode full`).
- `verify_reproducibility.py`: Comprehensive audit script for CSV re-scoring, raw-image branch evaluation, pre/post-export parity, and cross-precision/device/batch checks.
- `generate_report_figures.py`: Generates vector PDF figures from logged experimental runs using relative `--data-root` paths.

## Inference and Scoring with the Supplied Checkpoint

Run 100% offline test inference (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) using the final saved checkpoint:

```bash
python code/train_and_predict.py --mode predict --checkpoint model/final_model.pt --test-dir /path/to/AIAA2205Project/Test --output test_predictions.csv --batch-size 64
```

Generate and score captions from raw images on the course validation split:

```bash
python code/train_and_predict.py --mode verify-val --data-root /path/to/AIAA2205Project --checkpoint model/final_model.pt --output reproduction/verified_val.csv --batch-size 64
```

Run the full precision/device/export parity audit (`verification_report.json`):

```bash
python code/verify_reproducibility.py --data-root /path/to/AIAA2205Project --checkpoint model/final_model.pt --batch-size 32 --cpu-subset 200
```

Verified replay results on `model/final_model.pt` (`167,983,563` bytes):
- **CSV re-scoring** (`experiments/final_val_predictions.csv`): `0.709080` on both CUDA and CPU (`CIDEr-D=3.3024`, `BLEU-4=0.4300`, `ROUGE-L=0.6437`).
- **Fresh raw-image CUDA `bfloat16` (`--batch-size 64`)**: `0.709080` (`2,500 / 2,500` exact match with `experiments/final_val_predictions.csv`); `test_predictions.csv` (`2,625` rows, `2,306` unique captions) is byte-identical across runs.
- **Precision / batch / CPU sensitivity (`--batch-size 32`)**: `cuda_bf16` = `0.708857` (`2,483 / 2,500` match vs `bs=64`, `2,500 / 2,500` pre/post-export parity), `cuda_fp16` = `0.708520` (`2,413 / 2,500`), `cuda_fp32` = `0.708448` (`2,414 / 2,500`); 200-image CPU `float32` matches `cuda_fp32` `200 / 200` and `cuda_bf16` `195 / 200`.

## Rebuild the Two-Branch Model from the Course Dataset

Point `--data-root` at the extracted course release (`Training/`, `Validation/`, `Test/`, `Training_Labels.csv`, `Validation_Labels.csv`, `Text_Embedding_Model/`). Once `facebook/dinov2-with-registers-small` (revision `0d9846e56b43a21fa46d7f3f5070f0506a5795a9`) is in the Hugging Face cache, the full pipeline runs offline:

```bash
python code/train_and_predict.py --mode full --data-root /path/to/AIAA2205Project --batch-size 32
```

Each invocation writes an isolated run directory under `--work-dir` (default `reproduction/`) containing `model/final_model.pt`, `model/vocab.json`, `validation_predictions.csv`, `test_predictions.csv`, `reproduction_manifest.json`, and `experiments/` (feature cache ~7.5 GB, checkpoints, configs, histories, and summaries).

### Branch Training and Selection

The two Stage-2 runs share the original and horizontally flipped training features and original validation features at 280 pixels, fitting `WordTokenizer(min_freq=1)` (`2,095` tokens) strictly on `Training_Labels.csv`. Stage 3 resumes from each Stage-2 checkpoint and fine-tunes the bridge, decoder, and top 4 ViT blocks on augmented raw images.

| Phase | Run | Input | Decoder width / layers / heads | Epochs | Batch × accum | Bridge/decoder LR | Encoder LR | Weight decay | Dropout / DropPath |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| Stage 2 | `exp06d_dino_small_280_d512_L6` | 280 | 512 / 6 / 8 | 20 | 128 × 1 | 3e-4 | frozen | 0.05 | 0.25 / 0.10 |
| Stage 2 | `exp05d_dinov2_small_280` | 280 | 384 / 4 / 6 | 22 | 128 × 1 | 4e-4 | frozen | 0.04 | 0.22 / 0.08 |
| Stage 3 | `exp07b_stage3_dino_small_280_d512_L6` | 280 | 512 / 6 / 8 | 10 | 32 × 2 | 6e-5 | 1.5e-5 | 0.02 | 0.25 / 0.10 |
| Stage 3 | `exp07d_stage3_dino_small_336_d384` | 336 | 384 / 4 / 6 | 8 | 24 × 2 | 5e-5 | 1.2e-5 | 0.02 | 0.22 / 0.08 |

All runs use seed `42` and label smoothing `0.1`. Stage-2 EMA is `0.985` (greedy selection every 2 epochs); Stage-3 EMA is `0.99` (Beam-3 `lp=0.7` selection every epoch). The two Stage-3 branches are ensembled (`0.55 / 0.45`) and exported in FP16 with `beam_size=8, length_penalty=0.5, min_len=4, max_len=30, no_repeat_ngram_size=3, tta_hflip=True, use_mbr=True, mbr_temp=0.3, image_size=336`.

### Evidence for Reconstruction & Verified `--mode full` Retraining Results

The original run configs document `exp06d`, `exp05d`, and `exp07b`. The historical `exp07d` run crashed on post-training FP16 reload before writing `config.json`/`history.json`, leaving `best.pt` and `val_predictions.csv`. Tensor inspection confirms that `exp07d/best.pt` keeps `exp05d`'s `20×20` positional table and `d=384, L=4, H=6` decoder, overrides the encoder to `336×336`, and fine-tunes only the top 4 ViT blocks (`layer.8..11` + `layernorm`, 74 changed tensors; 150 lower tensors identical to pretrained FP16). The `exp07d` 8-epoch `24×2` schedule (`lr=5e-5 / 1.2e-5`) is a reconstructed schedule.

Executing `--mode full` end-to-end (`experiments/reproduction_full_seed42/`) yielded:
- `exp06d` (Stage 2): Greedy `0.690125`, Beam-5 `0.694673`
- `exp05d` (Stage 2): Greedy `0.682996`, Beam-5 `0.689202`
- `exp07b` (Stage 3, 280px): FP32-EMA Beam-3 `0.699899`, FP16-reload Beam-3 `0.698621`, Final Preset `0.700181`
- `exp07d` (Stage 3, 336px, reconstructed schedule): Init zero-shot Beam-3 `0.693711`, FP32-EMA Beam-3 `0.696966`, FP16-reload Beam-3 `0.696774`, Final Preset `0.699429`
- **Retrained Ensemble**: `0.708761` MiniLM cosine (`CIDEr-D=3.3072`, `BLEU-4=0.4301`, `ROUGE-L=0.6427`; `64/64` pre/post-export parity). Because the historical `model/final_model.pt` (`0.709080`) scores higher on Validation, it is preserved as the final submission checkpoint.
