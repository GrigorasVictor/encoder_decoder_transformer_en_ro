# EN → RO Encoder-Decoder Transformer

A PyTorch Encoder-Decoder Transformer (~90.25M parameters) trained from scratch for English-to-Romanian machine translation on the OPUS EUbookshop v2 parallel corpus.

## Pretrained Weights

Weights (`model.safetensors` & `tmodel_best.pt`) and tokenizers (`tokenizer_en.json`, `tokenizer_ro.json`) are hosted on Hugging Face:
- **Hugging Face Hub**: [OmegaNightKing/en_ro_encoder_decoder_transformer](https://huggingface.co/OmegaNightKing/en_ro_encoder_decoder_transformer)

## Project Structure

```text
.
├── local/                  # Single-GPU local training pipeline (6 GB VRAM + AMP)
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── kaggle/                 # Multi-GPU DDP training pipeline (2x NVIDIA T4 + time budget)
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── attention_visual.ipynb  # Full validation evaluation (PPL, BLEU-4, chrF, ROUGE-L, error analysis, attention)
├── inference.ipynb         # Lightweight custom sentence translation & attention head visualization
├── export_to_hf.py         # Export weights to safetensors and upload to Hugging Face Hub
├── data/                   # Place OPUS EUbookshop EN-RO Moses files here
├── results/                # Evaluation outputs / exported figures
└── requirements.txt
```

## Architecture & Evaluation Results

- **Architecture**: 6 Encoder + 6 Decoder layers (`d_model=512`, `h=8`, `d_ff=2048`, `seq_len=160`, `WordLevel` 30k vocab/language)
- **Training**: 35 epochs on 2× NVIDIA T4 (259,240 train / 13,644 validation pairs)

| Decoding Strategy | Perplexity (PPL) | BLEU-4 | chrF | ROUGE-L | WER (%) | CER (%) |
|---|---:|---:|---:|---:|---:|---:|
| Greedy (`beam=1`) | 8.33 | 25.69 | 53.30 | 42.76 | 75.3 | 49.3 |
| **Beam Search (`beam=4`)** | **8.33** | **26.93** | **54.54** | **44.21** | **71.4** | **48.3** |

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset (for training/evaluation) from [OPUS EUbookshop v2 (EN-RO Moses format)](https://opus.nlpl.eu/EUbookshop-v2.php) and place `EUbookshop.en-ro.en`, `EUbookshop.en-ro.ro`, and `EUbookshop.en-ro.ids` into `data/`.
3. Download `tmodel_best.pt` (into `output/`) and `tokenizer_en.json`, `tokenizer_ro.json` (into project root) from [Hugging Face](https://huggingface.co/OmegaNightKing/en_ro_encoder_decoder_transformer).
4. Run inference or evaluation:
   - Open `inference.ipynb` for custom translation and attention maps.
   - Open `attention_visual.ipynb` for full validation metrics.
   - Train locally: `python local/train.py`
   - Train on 2× GPUs (DDP): `torchrun --nproc_per_node=2 kaggle/train.py --time-budget-hours 11`
