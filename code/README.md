# AIAA 2205 Image Captioning — Source Code

This directory contains the complete, modular implementation for training, validating, and running offline test inference for our image captioning system.

## Environment Setup

Run the examples from the repository root or the extracted `Group_61/` folder. Create a CPython 3.11 environment. The reference CPU setup uses CPython 3.11.13, PyTorch 2.9.1, torchvision 0.24.1, Transformers 4.57.1, tokenizers 0.22.1, pandas 2.2.3, NumPy 2.3.5 and Pillow 11.3.0.

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt transformers==4.57.1 tokenizers==0.22.1 pandas==2.2.3 numpy==2.3.5 pillow==11.3.0
```

For full-data training, use a matching CUDA build of PyTorch and torchvision and a GPU with bfloat16 support. Training uses CUDA bfloat16 autocast when CUDA is available and float32 on CPU. Device, library and precision differences can affect predictions. The feature cache alone occupies roughly 8 GB with the complete course dataset.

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

## Inference and scoring with the supplied checkpoint

Run 100% offline test inference using the final saved checkpoint:

```bash
python code/train_and_predict.py --mode predict --checkpoint model/final_model.pt --test-dir /path/to/AIAA2205Project/Test --output reproduced_test.csv
```

Generate and score captions using the course validation data:

```bash
python code/train_and_predict.py --mode verify-val --data-root /path/to/AIAA2205Project --checkpoint model/final_model.pt --output reproduced_validation.csv
```

Use a smaller `--batch-size` for final inference if memory is limited. The CPU replay used a batch size of 8.

## Rebuild the two-branch model from the course dataset

Point `--data-root` at the extracted course release. This directory must have `Training/`, `Validation/`, `Test/`, `Training_Labels.csv`, `Validation_Labels.csv` and `Text_Embedding_Model/`. The first run downloads the pure-vision backbone `facebook/dinov2-with-registers-small` at revision `0d9846e56b43a21fa46d7f3f5070f0506a5795a9`. Once that revision is in the Hugging Face cache, the same run can work offline.

```bash
python code/train_and_predict.py --mode full --data-root /path/to/AIAA2205Project --work-dir ../iai-reproduction
```

The entry point prints and runs the component commands. Each invocation uses a new directory under `--work-dir` (default `reproduction/`). The run directory contains `model/final_model.pt`, `validation_predictions.csv`, `test_predictions.csv`, and `experiments/` with caches, saved branch checkpoints, training configurations, histories and summaries.

### Branch training and selection

The two Stage-2 runs share the original and horizontally flipped training features and the original validation features at 280 pixels. Both fit the word vocabulary on training captions with minimum frequency one. They train the spatial bridge and the randomly initialized, ungated SwiGLU–RoPE decoder with a frozen image encoder. Stage 3 initializes from the selected Stage-2 checkpoint, then fine-tunes the bridge, decoder, and top four vision blocks on training images.

| Phase | Run | Input | Decoder width / layers / heads | Epochs | Batch × accumulation | Bridge/decoder LR | Encoder LR | Weight decay |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| Stage 2 | `exp06d_dino_small_280_d512_L6` | 280 | 512 / 6 / 8 | 20 | 128 × 1 | 3e-4 | frozen | 0.05 |
| Stage 2 | `exp05d_dinov2_small_280` | 280 | 384 / 4 / 6 | 22 | 128 × 1 | 4e-4 | frozen | 0.04 |
| Stage 3 | `exp07b_stage3_dino_small_280_d512_L6` | 280 | 512 / 6 / 8 | 10 | 32 × 2 | 6e-5 | 1.5e-5 | 0.02 |
| Stage 3 | `exp07d_stage3_dino_small_336_d384` | 336 | 384 / 4 / 6 | 8 | 24 × 2 | 5e-5 | 1.2e-5 | 0.02 |

All runs use seed 42 and label smoothing 0.1. Stage-2 EMA is 0.985. Dropout and stochastic depth are 0.25 / 0.10 in `exp06d` and 0.22 / 0.08 in `exp05d`; each decoder keeps those values during Stage 3. Stage-3 EMA is 0.99, with the raw-image augmentations implemented in `train.py` and `dataset.py`.

Stage 2 selects the EMA checkpoint with the highest frozen MiniLM mean cosine on Validation using greedy decoding, evaluated every two epochs and at the last epoch. Stage 3 evaluates after every epoch and selects by the same metric with beam width 3 and length penalty 0.7. Ties keep the earlier checkpoint. The two selected Stage-3 checkpoints feed the ensemble in that order, with probability weights 0.55 / 0.45. The export uses FP16 storage and the selected decoding preset: 336-pixel input, beam width 8, length penalty 0.5, lengths 4–30, 3-gram blocking, horizontal-flip TTA, and MBR with temperature 0.3 and training-only IDF. The new exported checkpoint is evaluated on Validation before final Test inference. Validation captions are used for scoring and checkpoint selection.

### Evidence for the reconstruction

The published run configurations record the two Stage-2 settings and the 280-pixel Stage-3 settings. In both released branches, all 150 frozen embedding and lower-block tensors match the pinned backbone after conversion to FP16. The original `exp07d` run configuration is unavailable. The released checkpoint records a 336-pixel encoder, a retained 20×20 positional table, and a decoder matching `exp05d`. The reproduction therefore initializes from `exp05d` at 280 pixels and overrides the encoder and input size to 336 for fine-tuning. The eight-epoch schedule, batch and accumulation, learning rates, and seed for that branch are reconstruction choices. Use the supplied `model/final_model.pt` for the released weights and `--mode full` to train a new instance of the model.
