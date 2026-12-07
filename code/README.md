# AIAA 2205 Image Captioning — Source Code

This directory contains the complete, modular implementation for training, validating, and running offline test inference for our image captioning system.

## Environment Setup

```bash
conda activate torch
pip install -r requirements.txt
```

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
- `train.py`: Unified training script for Stage 2 (frozen features), Stage 3 (end-to-end partial backbone fine-tuning), and Stage 4 (mixed XE + SCST).
- `decode_search.py`: Systematic decoding sweep (Greedy, Beam Search, Length Penalty, TTA-HFlip, MBR, Ensemble) and checkpoint export.
- `train_and_predict.py`: Reproducible CLI entrypoint for offline test inference, validation verification, and end-to-end training.
- `generate_report_figures.py`: Generates vector PDF figures from logged experimental runs for the CVPR report.

## Quick Commands

Run 100% offline test inference using the final saved checkpoint:

```bash
python code/train_and_predict.py --mode predict --checkpoint model/final_model.pt --test-dir Test --output test_predictions.csv
```

Verify Validation MiniLM cosine similarity from the offline checkpoint:

```bash
python code/train_and_predict.py --mode verify-val --checkpoint model/final_model.pt
```
