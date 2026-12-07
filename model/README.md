# Trained Model Checkpoints

## `final_model.pt` (Final Submission Checkpoint)

- **File Size**: `167,983,563` bytes (`167.98 MB`, strictly `< 200,000,000` bytes).
- **Architecture**: Two-branch Multi-Resolution Ensemble (`EnsembleCaptioningSystem`, probability-space weights `0.55 / 0.45`):
  - **Branch 1 (`0.55` weight)**: `dinov2_small_reg` (`280x280`, `20x20=400` spatial patch tokens + `1 CLS` + `4` register tokens; top 4 ViT blocks fine-tuned end-to-end) + `SingleStreamSpatialFusion` + from-scratch `CustomTransformerDecoder` (`d_model=512`, `n_layers=6`, `n_heads=8`, `SwiGLU`, `RoPE`, `RMSNorm`, un-gated cross-attention, tied embeddings).
  - **Branch 2 (`0.45` weight)**: `dinov2_small_reg` (`336x336`, `24x24=576` spatial patch tokens + `1 CLS` + `4` register tokens; top 4 ViT blocks fine-tuned end-to-end) + `SingleStreamSpatialFusion` + from-scratch `CustomTransformerDecoder` (`d_model=384`, `n_layers=4`, `n_heads=6`, `SwiGLU`, `RoPE`, `RMSNorm`, un-gated cross-attention, tied embeddings).
- **Tokenizer**: From-scratch `WordTokenizer(min_freq=1)` (`2,095` tokens fitted solely on `Training_Labels.csv`; also exported to `model/vocab.json`).
- **Default Decoding Config**: Beam Search (`beam_size=8`, `length_penalty=0.5`, `no_repeat_ngram_size=3`, `min_len=4`, `max_len=30`), Test-Time Horizontal Flip Augmentation (`tta_hflip=True`), and Minimum Bayes Risk (`use_mbr=True`, `mbr_temp=0.3`) consensus reranking over the embedded training-corpus IDF table.
- **Verified Offline Validation Performance** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):
  - Official `all-MiniLM-L6-v2` Mean Cosine Similarity: **`0.709080`** (vs. `0.512660` example predictions -> **+40.30% normalized gap closure**).
  - Corpus Metrics: `CIDEr-D = 3.3024`, `BLEU-4 = 0.4300`, `ROUGE-L = 0.6437`, `BLEU-1 = 0.6473`.

## Offline Loading & Inference

`final_model.pt` embeds all FP16 weights, `Dinov2WithRegistersConfig` dicts, tokenizer vocabulary, decoding hyperparameters, and training-corpus IDF statistics, so it runs 100% offline:

```python
import sys
sys.path.insert(0, "code")
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from model import load_final_checkpoint, generate_captions

system, decode_kwargs, mbr_metrics = load_final_checkpoint("model/final_model.pt", device=torch.device("cuda"))
img = TF.to_tensor(Image.open("Test/test_00001.jpg").convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)).unsqueeze(0).cuda()
caption = generate_captions(
    system,
    img,
    beam_size=decode_kwargs["beam_size"],
    max_len=decode_kwargs["max_len"],
    min_len=decode_kwargs["min_len"],
    length_penalty=decode_kwargs["length_penalty"],
    no_repeat_ngram_size=decode_kwargs["no_repeat_ngram_size"],
    tta_hflip=decode_kwargs["tta_hflip"],
    mbr_metrics=mbr_metrics,
)[0]
print(caption)
```

## Standalone From-Scratch Text Decoder Checkpoints

Trained solely as autoregressive language models on `Training_Labels.csv` (`25` epochs):
- `text_decoder_pretrained.pt` (`d_model=384, n_layers=4, n_heads=6, SwiGLU+RoPE`): best validation PPL **`4.80`**.
- `text_decoder_pretrained_d320.pt` (`d_model=320, n_layers=4, n_heads=5, SwiGLU+RoPE`): best validation PPL **`4.75`**.
- `text_decoder_pretrained_d512.pt` (`d_model=512, n_layers=6, n_heads=8, SwiGLU+RoPE`): best validation PPL **`4.85`**.
