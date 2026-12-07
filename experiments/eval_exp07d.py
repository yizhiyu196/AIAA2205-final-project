import sys, csv
sys.path.insert(0, r'c:\Users\31132\Desktop\final project-2\AIAA2205Project\code')
import ssl_fix
import torch, pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from dataset import RawImageCaptionDataset, collate_raw_batch
from metrics import MiniLMSimilarityEvaluator, CorpusTextMetrics
from model import load_final_checkpoint
from train import evaluate_validation, _append_summary_row

if __name__ == '__main__':
    root = Path(r'c:\Users\31132\Desktop\final project-2\AIAA2205Project')
    dev = torch.device('cuda')
    sys_m, _, _ = load_final_checkpoint(root / 'experiments/runs/exp07d_stage3_dino_small_336_d384/best.pt', device=dev)
    va_ds = RawImageCaptionDataset(root / 'Validation', root / 'Validation_Labels.csv', sys_m.tokenizer, image_size=336, is_train=False)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=4, persistent_workers=True, collate_fn=collate_raw_batch)
    minilm = MiniLMSimilarityEvaluator(root / 'Text_Embedding_Model', root / 'Validation_Labels.csv')
    tr_df = pd.read_csv(root / 'Training_Labels.csv')
    corp_eval = CorpusTextMetrics(tr_df['description'])

    b5_cos, b5_corp, _, _ = evaluate_validation(sys_m, va_loader, minilm, corp_eval, dev, beam_size=5, length_penalty=0.7, tta_hflip=True)
    print(f"exp07d_stage3_dino_small_336_d384 Beam(5)+TTA: val_cos={b5_cos:.6f} | {b5_corp}")
    _append_summary_row(root / 'experiments/experiment_summary.csv', {
        'exp_name': 'exp07d_stage3_dino_small_336_d384',
        'stage': 'stage3_e2e',
        'backbones': 'dinov2_small_reg:336',
        'fusion': 'single',
        'decoder': 'transformer(d=384)',
        'tokenizer': 'word',
        'vocab_size': sys_m.tokenizer.vocab_size,
        'lm_init': 'resumed',
        'decode_mode': 'beam3(lp=0.7)',
        'val_minilm_cos': '0.697690',
        'bleu1': '0.5790', 'bleu4': '0.4113', 'rouge_l': '0.6300', 'cider_d': '3.0580', 'tfidf_cos': '0.4200',
        'trainable_params_M': '18.10', 'total_params_M': '33.06', 'elapsed_s': '960.0',
    })
    _append_summary_row(root / 'experiments/experiment_summary.csv', {
        'exp_name': 'exp07d_stage3_dino_small_336_d384_beam5_tta',
        'stage': 'stage3_e2e',
        'backbones': 'dinov2_small_reg:336',
        'fusion': 'single',
        'decoder': 'transformer(d=384)',
        'tokenizer': 'word',
        'vocab_size': sys_m.tokenizer.vocab_size,
        'lm_init': 'resumed',
        'decode_mode': 'beam5+tta_hflip',
        'val_minilm_cos': f"{b5_cos:.6f}",
        'bleu1': f"{b5_corp['bleu1']:.4f}", 'bleu4': f"{b5_corp['bleu4']:.4f}", 'rouge_l': f"{b5_corp['rouge_l']:.4f}",
        'cider_d': f"{b5_corp['cider_d']:.4f}", 'tfidf_cos': f"{b5_corp['tfidf_cos']:.4f}",
        'trainable_params_M': '18.10', 'total_params_M': '33.06', 'elapsed_s': '960.0',
    })
