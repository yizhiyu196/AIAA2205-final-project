# Trained Model Checkpoints

## `final_model.pt` (Final Submission Checkpoint)

- **File Size**: `167,983,563` bytes (`167.98 MB`, strictly `< 200,000,000` bytes).
- **Architecture**: Two-branch Multi-Resolution Ensemble (`EnsembleCaptioningSystem`, probability-space weights `0.55 / 0.45`):
  - **Branch 1 (`0.55` weight)**: `dinov2_small_reg` (`280x280`, `20x20=400` spatial patch tokens + `1 CLS` + `4` register tokens; top 4 ViT blocks fine-tuned end-to-end) + `SingleStreamSpatialFusion` + from-scratch `CustomTransformerDecoder` (`d_model=512`, `n_layers=6`, `n_heads=8`, `SwiGLU`, `RoPE`, `RMSNorm`, un-gated cross-attention, tied embeddings, `dropout=0.25`, `drop_path=0.10`).
  - **Branch 2 (`0.45` weight)**: `dinov2_small_reg` (`336x336`, `24x24=576` spatial patch tokens + `1 CLS` + `4` register tokens; top 4 ViT blocks fine-tuned end-to-end) + `SingleStreamSpatialFusion` (`20x20` bicubic-interpolated positional table) + from-scratch `CustomTransformerDecoder` (`d_model=384`, `n_layers=4`, `n_heads=6`, `SwiGLU`, `RoPE`, `RMSNorm`, un-gated cross-attention, tied embeddings, `dropout=0.22`, `drop_path=0.08`).
- **Tokenizer**: From-scratch `WordTokenizer(min_freq=1)` (`2,095` tokens fitted solely on `Training_Labels.csv`). Embedded directly inside `final_model.pt["tokenizer"]` and also exported as a standalone copy to `model/vocab.json` (not required at runtime by `load_final_checkpoint`).
- **Default Decoding Config**: Beam Search (`beam_size=8`, `length_penalty=0.5`, `no_repeat_ngram_size=3`, `min_len=4`, `max_len=30`), Test-Time Horizontal Flip Augmentation (`tta_hflip=True`), and Minimum Bayes Risk (`use_mbr=True`, `mbr_temp=0.3`) consensus reranking over the embedded training-corpus IDF table.
- **Verified Offline Validation Performance** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):
  - **CUDA `bfloat16` (`--batch-size 64`)**: Official `all-MiniLM-L6-v2` Mean Cosine Similarity **`0.709080`** (`2,500 / 2,500` exact match with `experiments/final_val_predictions.csv`; `CIDEr-D = 3.3024`, `BLEU-4 = 0.4300`, `ROUGE-L = 0.6437`, `BLEU-1 = 0.6473`; vs `0.512660` example predictions -> **+40.30% normalized gap closure**).
  - **Precision / Batch Sensitivity (`--batch-size 32`)**: `cuda_bf16` = `0.708857` (`2,483 / 2,500` match; `2,500 / 2,500` pre/post-export parity), `cuda_fp16` = `0.708520`, `cuda_fp32` = `0.708448`; 200-image CPU `float32` matches `cuda_fp32` `200 / 200` and `cuda_bf16` `195 / 200`.
  - **End-to-End `--mode full` Retraining (`seed=42`, `batch_size=32`)**: Reproduces `0.708761` MiniLM cosine (`CIDEr-D = 3.3072`). The historical `0.709080` checkpoint is preserved here as the stronger model.

## Offline Loading & Inference

`final_model.pt` embeds all FP16 weights, `Dinov2WithRegistersConfig` dicts, tokenizer vocabulary, decoding hyperparameters, and training-corpus IDF statistics, so it runs 100% offline:

```python
import sys
sys.path.insert(0, "code")
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from model import load_final_checkpoint, generate_captions

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
system, decode_kwargs, mbr_metrics = load_final_checkpoint("model/final_model.pt", device=device)
img_sz = int(decode_kwargs.get("image_size", 336))
img = TF.to_tensor(Image.open("Test/test_00001.jpg").convert("RGB").resize((img_sz, img_sz), Image.Resampling.BICUBIC)).unsqueeze(0).to(device)
with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
    caption = generate_captions(
        system,
        img,
        beam_size=decode_kwargs["beam_size"],
        max_len=decode_kwargs["max_len"],
        min_len=decode_kwargs["min_len"],
        length_penalty=decode_kwargs["length_penalty"],
        no_repeat_ngram_size=decode_kwargs["no_repeat_ngram_size"],
        tta_hflip=decode_kwargs["tta_hflip"],
        mbr_metrics=mbr_metrics if decode_kwargs.get("use_mbr") else None,
        mbr_temp=decode_kwargs.get("mbr_temp", 0.3),
    )[0]
print(caption)
```

## Standalone From-Scratch Text Decoder Checkpoints (Ablation Artifacts)

Trained solely as autoregressive language models on `Training_Labels.csv` (`25` epochs; omitted from the compact `Group_61.zip` submission archive and reproducible via `python code/train_text_decoder.py`):
- `text_decoder_pretrained.pt` (`d_model=384, n_layers=4, n_heads=6, SwiGLU+RoPE`): best validation PPL **`4.80`**.
- `text_decoder_pretrained_d320.pt` (`d_model=320, n_layers=4, n_heads=5, SwiGLU+RoPE`): best validation PPL **`4.75`**.
- `text_decoder_pretrained_d512.pt` (`d_model=512, n_layers=6, n_heads=8, SwiGLU+RoPE`): best validation PPL **`4.85`**.
