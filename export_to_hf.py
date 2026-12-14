import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT_DIR = Path(__file__).resolve().parent
LOCAL_DIR = ROOT_DIR / "local"
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

from config import get_config


MODEL_CARD = """---
language:
- en
- ro
tags:
- translation
- transformer
- encoder-decoder
- pytorch
- safetensors
datasets:
- opus_eubookshop
metrics:
- bleu
- chrf
---

# EN → RO Encoder-Decoder Transformer

A custom Encoder-Decoder Transformer (~90.25M parameters) trained from scratch in PyTorch for English-to-Romanian translation on the OPUS EUbookshop v2 parallel corpus.

## Model Architecture

- **Type**: Pre-LN Encoder-Decoder Transformer (`model.py`)
- **Layers**: 6 Encoder + 6 Decoder (`N=6`)
- **Hidden Size**: `d_model=512`, `d_ff=2048`, `h=8` attention heads, `dropout=0.1`
- **Context Length**: `seq_len=160`
- **Tokenization**: `WordLevel` (`vocab_size=30,000` EN / `30,000` RO)
- **Parameters**: 90,250,544

## Training & Evaluation Results

Trained for 35 epochs (141,785 global steps, best checkpoint at epoch 34) on 2× NVIDIA T4 GPUs (DDP + FP16 AMP) using 259,240 training pairs and 13,644 validation pairs.

| Metric (Validation, 200 samples) | Greedy (`beam=1`) | Beam Search (`beam=4`) |
|---|---:|---:|
| **Validation Cross-Entropy (no smoothing)** | 2.1204 | 2.1204 |
| **Perplexity (PPL)** | 8.33 | 8.33 |
| **BLEU-4** | 25.69 | **26.93** |
| **chrF** | 53.30 | **54.54** |
| **ROUGE-L** | 42.76 | **44.21** |
| **WER (%)** | 75.3 | **71.4** |
| **CER (%)** | 49.3 | **48.3** |
| **Length Ratio** | 1.013 | 0.978 |

## Repository Contents

- `model.safetensors` — Inference weights only (~360 MB, recommended for inference)
- `tmodel_best.pt` — Full PyTorch training checkpoint (model + AdamW optimizer + LR scheduler + scaler, ~1.08 GB, for resuming training)
- `tokenizer_en.json` / `tokenizer_ro.json` — WordLevel tokenizers
- `config.json` — Model architecture and checkpoint metadata

## Limitations

- Trained on EUbookshop (European Union administrative, legal, and institutional documents); domain shift applies on informal/conversational text.
- Uses a `WordLevel` vocabulary (30k words/language), resulting in ~1.6% EN / ~3.3% RO OOV (`[UNK]`) rate on rare words or ALL-CAPS headings.

## Dataset Citation

J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in OPUS*. In Proceedings of the 8th International Conference on Language Resources and Evaluation (LREC 2012).
"""


def export_artifacts(ckpt_path: Path, export_dir: Path, include_full_ckpt: bool = True) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tok_en = ROOT_DIR / "tokenizer_en.json"
    tok_ro = ROOT_DIR / "tokenizer_ro.json"
    if not tok_en.exists() or not tok_ro.exists():
        raise FileNotFoundError("Missing tokenizer_en.json or tokenizer_ro.json in project root.")

    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in ckpt["model_state_dict"].items()}

    safetensors_path = export_dir / "model.safetensors"
    print(f"Saving weights-only safetensors -> {safetensors_path} ...")
    save_file(state_dict, str(safetensors_path))

    cfg = get_config()
    meta = {
        "architecture": "EncoderDecoderTransformer",
        "d_model": cfg["d_model"],
        "N": cfg["N"],
        "h": cfg["h"],
        "d_ff": cfg["d_ff"],
        "seq_len": cfg["seq_len"],
        "dropout": cfg["dropout"],
        "vocab_size_src": cfg["vocab_size"],
        "vocab_size_tgt": cfg["vocab_size"],
        "lang_src": cfg["lang_src"],
        "lang_tgt": cfg["lang_tgt"],
        "epoch": ckpt.get("epoch"),
        "global_step": ckpt.get("global_step"),
        "val_loss": ckpt.get("val_loss"),
        "best_val_loss": ckpt.get("best_val_loss"),
    }
    (export_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (export_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")

    shutil.copy2(tok_en, export_dir / "tokenizer_en.json")
    shutil.copy2(tok_ro, export_dir / "tokenizer_ro.json")

    if include_full_ckpt:
        dst_ckpt = export_dir / ckpt_path.name
        print(f"Copying full checkpoint -> {dst_ckpt} ...")
        shutil.copy2(ckpt_path, dst_ckpt)

    print("Export complete! Files ready in", export_dir)
    for p in sorted(export_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / (1024 ** 2):.1f} MB)")


def upload_to_hub(export_dir: Path, repo_id: str, token: str | None = None) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"Uploading {export_dir} -> https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload EN-RO Transformer weights (model.safetensors, tmodel_best.pt, tokenizers, config, model card)",
    )
    print(f"Upload finished: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Export and upload EN-RO Transformer to Hugging Face Hub")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "output" / "tmodel_best.pt"))
    parser.add_argument("--export-dir", type=str, default=str(ROOT_DIR / "hf_export"))
    parser.add_argument("--repo-id", type=str, default="OmegaNightKing/en_ro_encoder_decoder_transformer")
    parser.add_argument("--export-only", action="store_true", help="Only build hf_export/ without uploading")
    parser.add_argument("--no-full-ckpt", action="store_true", help="Exclude tmodel_best.pt and upload safetensors only")
    args = parser.parse_args()

    export_dir = Path(args.export_dir)
    export_artifacts(Path(args.ckpt), export_dir, include_full_ckpt=not args.no_full_ckpt)
    if not args.export_only:
        upload_to_hub(export_dir, args.repo_id)


if __name__ == "__main__":
    main()
