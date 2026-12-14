import argparse
from collections import Counter
from contextlib import nullcontext
import math
from functools import partial
import os
from pathlib import Path
import random
import shutil
import time
import warnings

START_TIME = time.time()

# Avoid HuggingFace tokenizers fork warning when DataLoader num_workers > 0 on Linux/Kaggle
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from config import (
    get_config,
    get_output_dir,
    get_tokenizer_file_path,
    get_weights_file_path,
    get_weights_folder,
    latest_weights_file_path,
    list_epoch_weight_files,
    resolve_data_dir,
)
from dataset import BilingualDataset, causal_mask, load_local_parallel_corpus
from model import build_transformer

try:
    import wandb
except ImportError:
    wandb = None

try:
    import torchmetrics
except ImportError:
    torchmetrics = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training (WORLD_SIZE > 1) requires CUDA GPUs.")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl")
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _edit_distance(seq_a, seq_b) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _compute_fallback_metrics(predicted: list[str], expected: list[str]) -> tuple[float, float, float]:
    char_edits, char_total = 0, 0
    word_edits, word_total = 0, 0

    for pred, ref in zip(predicted, expected):
        char_edits += _edit_distance(list(pred), list(ref))
        char_total += max(len(ref), 1)

        pred_words = pred.split()
        ref_words = ref.split()
        word_edits += _edit_distance(pred_words, ref_words)
        word_total += max(len(ref_words), 1)

    cer = char_edits / max(char_total, 1)
    wer = word_edits / max(word_total, 1)

    max_n = 4
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    pred_len_total = 0
    ref_len_total = 0

    for pred, ref in zip(predicted, expected):
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        pred_len_total += len(pred_tokens)
        ref_len_total += len(ref_tokens)

        for n in range(1, max_n + 1):
            pred_ngrams = Counter(
                tuple(pred_tokens[i : i + n]) for i in range(max(0, len(pred_tokens) - n + 1))
            )
            ref_ngrams = Counter(
                tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1))
            )
            total_counts[n - 1] += sum(pred_ngrams.values())
            for ng, cnt in pred_ngrams.items():
                clipped_counts[n - 1] += min(cnt, ref_ngrams.get(ng, 0))

    if pred_len_total == 0 or clipped_counts[0] == 0 or total_counts[0] == 0:
        bleu = 0.0
    else:
        bp = 1.0 if pred_len_total > ref_len_total else math.exp(1.0 - ref_len_total / pred_len_total)
        log_prec_sum = 0.0
        valid_orders = 0
        for n_idx, (c, t) in enumerate(zip(clipped_counts, total_counts)):
            if t == 0:
                continue
            valid_orders += 1
            if n_idx == 0:
                log_prec_sum += math.log(c / t)
            else:
                log_prec_sum += math.log((c + 1.0) / (t + 1.0))
        bleu = bp * math.exp(log_prec_sum / max(valid_orders, 1))

    return cer, wer, bleu


def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")

    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.full((1, 1), sos_idx, dtype=source.dtype, device=device)

    while decoder_input.size(1) < max_len:
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        logits = model.project(out[:, -1])
        _, next_word = torch.max(logits, dim=1)
        next_token = torch.full((1, 1), next_word.item(), dtype=source.dtype, device=device)
        decoder_input = torch.cat([decoder_input, next_token], dim=1)

        if next_word.item() == eos_idx:
            break

    return decoder_input.squeeze(0)


def compute_validation_loss(
    model,
    val_loss_dataloader,
    loss_fn,
    tgt_vocab_size: int,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = 100,
) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loss_dataloader:
            encoder_input = batch["encoder_input"].to(device, non_blocking=True)
            decoder_input = batch["decoder_input"].to(device, non_blocking=True)
            encoder_mask = batch["encoder_mask"].to(device, non_blocking=True)
            decoder_mask = batch["decoder_mask"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                proj_output = model(encoder_input, decoder_input, encoder_mask, decoder_mask)
                loss = loss_fn(proj_output.view(-1, tgt_vocab_size), label.view(-1))

            total_loss += float(loss.item())
            num_batches += 1
            if max_batches is not None and num_batches >= max_batches:
                break

    return total_loss / max(num_batches, 1)


def run_validation(
    model,
    validation_ds,
    tokenizer_src,
    tokenizer_tgt,
    max_len,
    device,
    print_msg,
    global_step,
    use_wandb=False,
    num_examples=4,
    val_loss: float | None = None,
    max_printed_examples: int = 2,
):
    model.eval()
    count = 0

    expected = []
    predicted = []
    console_width = shutil.get_terminal_size((80, 20)).columns

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            assert encoder_input.size(0) == 1, "Batch size must be 1 for greedy validation decoding"

            model_out = greedy_decode(
                model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device
            )

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            target_decoded = tokenizer_tgt.decode(tokenizer_tgt.encode(target_text).ids)
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().tolist())

            expected.append(target_decoded)
            predicted.append(model_out_text)

            if count <= max_printed_examples:
                print_msg("-" * console_width)
                print_msg(f"{'SOURCE: ':>12}{source_text}")
                print_msg(f"{'TARGET: ':>12}{target_text}")
                print_msg(f"{'PREDICTED: ':>12}{model_out_text}")

            if count >= num_examples:
                print_msg("-" * console_width)
                break

    if torchmetrics is not None:
        cer = float(torchmetrics.CharErrorRate()(predicted, expected))
        wer = float(torchmetrics.WordErrorRate()(predicted, expected))
        bleu = float(torchmetrics.BLEUScore()(predicted, [[ref] for ref in expected]))
    else:
        cer, wer, bleu = _compute_fallback_metrics(predicted, expected)

    if val_loss is not None:
        ppl = math.exp(min(val_loss, 20.0))
        print_msg(
            f"Validation -> loss: {val_loss:.4f} | ppl: {ppl:.2f} | "
            f"CER: {cer:.4f} | WER: {wer:.4f} | BLEU: {bleu:.4f}"
        )
    else:
        print_msg(f"Validation metrics -> CER: {cer:.4f} | WER: {wer:.4f} | BLEU: {bleu:.4f}")

    if use_wandb and wandb is not None:
        metrics = {
            "validation/cer": cer,
            "validation/wer": wer,
            "validation/BLEU": bleu,
            "global_step": global_step,
        }
        if val_loss is not None:
            metrics["validation/loss"] = val_loss
        wandb.log(metrics)


def trim_collate(batch, src_pad_id: int, tgt_pad_id: int):
    """Default collate + trim padding to the longest sequence in the batch.

    Sequences are padded to seq_len=160 but the average sentence is ~30 tokens, so trimming
    cuts attention/FFN compute by several times without changing the loss.
    """
    from torch.utils.data.dataloader import default_collate

    out = default_collate(batch)
    enc_len = int((out["encoder_input"] != src_pad_id).sum(dim=1).max().item())
    dec_len = int((out["label"] != tgt_pad_id).sum(dim=1).max().item())
    out["encoder_input"] = out["encoder_input"][:, :enc_len]
    out["encoder_mask"] = out["encoder_mask"][..., :enc_len]
    out["decoder_input"] = out["decoder_input"][:, :dec_len]
    out["label"] = out["label"][:, :dec_len]
    out["decoder_mask"] = out["decoder_mask"][:, :, :dec_len, :dec_len]
    return out


def get_all_sentences(ds, lang):
    for item in ds:
        yield item["translation"][lang]


def get_or_build_tokenizer(
    config,
    ds,
    lang: str,
    data_dir: Path,
    force_rebuild: bool = False,
):
    tokenizer_path = get_tokenizer_file_path(config, lang)
    output_tokenizer_path = get_output_dir(config) / config["tokenizer_file"].format(lang)

    if not force_rebuild and tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # Mirror read-only input tokenizers into output_dir so Kaggle output stays self-contained
        if tokenizer_path.resolve() != output_tokenizer_path.resolve() and not output_tokenizer_path.exists():
            output_tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tokenizer_path, output_tokenizer_path)
        return tokenizer

    tokenizer_ds = ds
    if config.get("max_samples") is not None and config.get("tokenizer_use_full_corpus", True):
        try:
            tokenizer_ds = load_local_parallel_corpus(
                data_dir=data_dir,
                src_file=config["src_file"],
                tgt_file=config["tgt_file"],
                src_lang=config["lang_src"],
                tgt_lang=config["lang_tgt"],
                max_samples=None,
                ids_file=config.get("ids_file"),
                clean_corpus=config.get("clean_corpus", True),
                deduplicate=config.get("deduplicate", True),
                max_length_ratio=config.get("max_length_ratio", 3.0),
                verbose=False,
            )
        except FileNotFoundError:
            tokenizer_ds = ds

    save_path = output_tokenizer_path
    print(f"Building WordLevel tokenizer for '{lang}' -> {save_path} ...")
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(
        vocab_size=config.get("vocab_size", 30000),
        special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
        min_frequency=config.get("min_frequency", 2),
    )
    tokenizer.train_from_iterator(get_all_sentences(tokenizer_ds, lang), trainer=trainer)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))
    return tokenizer


def _build_dataloaders(
    config,
    return_val_loss_loader: bool = False,
    is_ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
):
    is_main = rank == 0
    lang_src = config["lang_src"]
    lang_tgt = config["lang_tgt"]
    seq_len = config["seq_len"]
    data_dir = resolve_data_dir(config)

    if is_main:
        print(
            f"Loading parallel corpus from {data_dir}/"
            f"({config['src_file']}, {config['tgt_file']}) ..."
        )

    ds_raw = load_local_parallel_corpus(
        data_dir=data_dir,
        src_file=config["src_file"],
        tgt_file=config["tgt_file"],
        src_lang=lang_src,
        tgt_lang=lang_tgt,
        max_samples=config.get("max_samples"),
        ids_file=config.get("ids_file"),
        clean_corpus=config.get("clean_corpus", True),
        deduplicate=config.get("deduplicate", True),
        max_length_ratio=config.get("max_length_ratio", 3.0),
        verbose=is_main,
    )
    if len(ds_raw) < 2:
        raise ValueError(f"Not enough parallel sentence pairs loaded ({len(ds_raw)}). Check data_dir: {data_dir}")
    if is_main:
        print(f"Loaded {len(ds_raw):,} clean parallel sentence pairs.")

    force_rebuild = bool(config.get("rebuild_tokenizers", False))

    # Build/copy tokenizers on rank 0 first to avoid write races across DDP processes
    if is_main:
        tokenizer_src = get_or_build_tokenizer(config, ds_raw, lang_src, data_dir, force_rebuild=force_rebuild)
        tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, lang_tgt, data_dir, force_rebuild=force_rebuild)

    if is_ddp:
        dist.barrier()

    if not is_main:
        src_tok_path = get_output_dir(config) / config["tokenizer_file"].format(lang_src)
        tgt_tok_path = get_output_dir(config) / config["tokenizer_file"].format(lang_tgt)
        if not src_tok_path.exists():
            src_tok_path = get_tokenizer_file_path(config, lang_src)
        if not tgt_tok_path.exists():
            tgt_tok_path = get_tokenizer_file_path(config, lang_tgt)
        tokenizer_src = Tokenizer.from_file(str(src_tok_path))
        tokenizer_tgt = Tokenizer.from_file(str(tgt_tok_path))

    if is_main:
        print(
            f"Vocab sizes -> {lang_src}: {tokenizer_src.get_vocab_size():,} | "
            f"{lang_tgt}: {tokenizer_tgt.get_vocab_size():,}"
        )

    filtered_ds = []
    max_len_src = 0
    max_len_tgt = 0
    chunk_size = 16384

    for start in range(0, len(ds_raw), chunk_size):
        chunk = ds_raw[start : start + chunk_size]
        src_encodings = tokenizer_src.encode_batch([item["translation"][lang_src] for item in chunk])
        tgt_encodings = tokenizer_tgt.encode_batch([item["translation"][lang_tgt] for item in chunk])

        for item, src_enc, tgt_enc in zip(chunk, src_encodings, tgt_encodings):
            src_ids = src_enc.ids
            tgt_ids = tgt_enc.ids
            if len(src_ids) == 0 or len(tgt_ids) == 0:
                continue
            if len(src_ids) + 2 > seq_len or len(tgt_ids) + 1 > seq_len:
                continue

            if len(src_ids) > max_len_src:
                max_len_src = len(src_ids)
            if len(tgt_ids) > max_len_tgt:
                max_len_tgt = len(tgt_ids)

            filtered_ds.append(
                {
                    "translation": item["translation"],
                    "src_ids": src_ids,
                    "tgt_ids": tgt_ids,
                }
            )

    if len(filtered_ds) < 2:
        raise ValueError(
            f"Only {len(filtered_ds)} pairs fit within seq_len={seq_len}. Increase seq_len in config.py."
        )

    if is_main:
        skipped = len(ds_raw) - len(filtered_ds)
        print(
            f"Kept {len(filtered_ds):,} pairs fitting seq_len={seq_len} "
            f"(filtered out {skipped:,} long/empty tokenized pairs)."
        )
        print(f"Max tokenized length -> {lang_src}: {max_len_src} | {lang_tgt}: {max_len_tgt}")

    val_ratio = float(config.get("val_split", 0.05))
    val_ds_size = max(1, int(val_ratio * len(filtered_ds)))
    train_ds_size = len(filtered_ds) - val_ds_size
    seed = int(config.get("seed", 42))
    generator = torch.Generator().manual_seed(seed)
    train_ds_raw, val_ds_raw = random_split(filtered_ds, [train_ds_size, val_ds_size], generator=generator)

    if is_main:
        print(f"Dataset split -> train: {train_ds_size:,} | val: {val_ds_size:,}")

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len)
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len)

    pin_memory = torch.cuda.is_available()
    num_workers = int(config.get("num_workers", 2))
    # On Windows, keep num_workers=0 if not explicitly overridden on Linux
    if os.name == "nt" and not config.get("_num_workers_explicit", False):
        num_workers = 0

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if is_ddp
        else None
    )

    collate = partial(
        trim_collate,
        src_pad_id=tokenizer_src.token_to_id("[PAD]"),
        tgt_pad_id=tokenizer_tgt.token_to_id("[PAD]"),
    )

    train_dataloader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=collate,
    )
    val_dataloader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate,
    )

    if not return_val_loss_loader:
        return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

    val_loss_dataloader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate,
    )
    return train_dataloader, train_sampler, val_dataloader, val_loss_dataloader, tokenizer_src, tokenizer_tgt


def get_ds(config):
    # Public API preserved for attention_visual.ipynb compatibility
    return _build_dataloaders(config, return_val_loss_loader=False)


def get_model(config, vocab_src_len, vocab_tgt_len):
    return build_transformer(
        vocab_src_len,
        vocab_tgt_len,
        config["seq_len"],
        config["seq_len"],
        d_model=config["d_model"],
        N=config.get("N", 6),
        h=config.get("h", 8),
        dropout=config.get("dropout", 0.1),
        d_feed_forward=config.get("d_ff", 2048),
    )


def _build_scheduler(optimizer, warmup_steps: int):
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)

    def _lr_lambda(step: int) -> float:
        s = max(step + 1, 1)
        if s <= warmup_steps:
            return s / warmup_steps
        return math.sqrt(warmup_steps / s)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _resolve_preload_path(config) -> str | None:
    preload = config.get("preload")
    if not preload:
        return None
    direct_path = Path(preload)
    if direct_path.is_file():
        return str(direct_path)
    if preload == "latest":
        return latest_weights_file_path(config)
    return get_weights_file_path(config, preload)


def _rotate_epoch_checkpoints(config, keep_last: int) -> None:
    if keep_last <= 0:
        return
    epoch_files = list_epoch_weight_files(config)
    for old_ckpt in epoch_files[:-keep_last]:
        try:
            old_ckpt.unlink()
        except OSError as exc:
            print(f"Warning: could not remove old checkpoint {old_ckpt}: {exc}")


def train_model(config):
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    try:
        set_seed(int(config.get("seed", 42)) + rank)

        if is_main:
            print(f"Using device: {device} | DDP: {is_ddp} (world_size={world_size})")
            if device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                print(f"GPU 0: {torch.cuda.get_device_name(device)} ({vram_gb:.1f} GB VRAM)")
                gpu_count = torch.cuda.device_count()
                if not is_ddp and gpu_count > 1:
                    print(
                        f"Note: Detected {gpu_count} CUDA GPUs, but running on 1 GPU. "
                        f"Launch with 'torchrun --nproc_per_node={gpu_count} train.py' to use all GPUs."
                    )
            print(f"Output directory: {get_output_dir(config)}")

        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        weights_folder = get_weights_folder(config)
        if is_main:
            weights_folder.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()

        (
            train_dataloader,
            train_sampler,
            val_dataloader,
            val_loss_dataloader,
            tokenizer_src,
            tokenizer_tgt,
        ) = _build_dataloaders(
            config,
            return_val_loss_loader=True,
            is_ddp=is_ddp,
            rank=rank,
            world_size=world_size,
        )

        src_vocab_size = tokenizer_src.get_vocab_size()
        tgt_vocab_size = tokenizer_tgt.get_vocab_size()

        raw_model = get_model(config, src_vocab_size, tgt_vocab_size).to(device)
        if is_main:
            total_params = sum(p.numel() for p in raw_model.parameters())
            eff_batch = config["batch_size"] * max(1, int(config.get("grad_accum_steps", 1))) * world_size
            print(
                f"Encoder-Decoder Transformer parameters: {total_params:,} | "
                f"Effective global batch size: {eff_batch}"
            )

        initial_epoch = 0
        global_step = 0
        best_val_loss = float("inf")
        loaded_state = None
        model_filename = _resolve_preload_path(config)

        if model_filename and Path(model_filename).exists():
            if is_main:
                print(f"Preloading checkpoint: {model_filename}")
            loaded_state = torch.load(model_filename, map_location=device, weights_only=False)
            try:
                raw_model.load_state_dict(loaded_state["model_state_dict"])
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Checkpoint {model_filename} does not match current model architecture/vocab. "
                    f"Set preload=None (or pass --no-preload) to start fresh.\nOriginal error: {exc}"
                ) from exc
            initial_epoch = int(loaded_state["epoch"]) + 1
            global_step = int(loaded_state.get("global_step", 0))
            best_val_loss = float(loaded_state.get("best_val_loss", float("inf")))
        elif is_main:
            print("No checkpoint found to preload, starting training from scratch.")

        model = (
            DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
            if is_ddp
            else raw_model
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=1e-4,
        )
        scheduler = _build_scheduler(optimizer, int(config.get("warmup_steps", 1000)))

        use_amp = bool(config.get("use_amp", True) and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if loaded_state is not None:
            if "optimizer_state_dict" in loaded_state:
                try:
                    optimizer.load_state_dict(loaded_state["optimizer_state_dict"])
                except ValueError:
                    if is_main:
                        print("Warning: Optimizer state incompatible; continuing with fresh optimizer state.")
            if "scheduler_state_dict" in loaded_state:
                scheduler.load_state_dict(loaded_state["scheduler_state_dict"])
            if "scaler_state_dict" in loaded_state and use_amp:
                scaler.load_state_dict(loaded_state["scaler_state_dict"])
            del loaded_state

        loss_fn = nn.CrossEntropyLoss(
            ignore_index=tokenizer_tgt.token_to_id("[PAD]"),
            label_smoothing=float(config.get("label_smoothing", 0.1)),
        ).to(device)

        use_wandb = bool(is_main and config.get("use_wandb", False) and wandb is not None)
        if use_wandb:
            wandb.init(project="pytorch-transformer-en-ro", config=config)
            wandb.define_metric("global_step")
            wandb.define_metric("validation/*", step_metric="global_step")
            wandb.define_metric("train/*", step_metric="global_step")

        grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1)))
        max_grad_norm = float(config.get("max_grad_norm", 1.0))
        keep_last = int(config.get("keep_last_checkpoints", 2))
        num_batches = len(train_dataloader)

        if initial_epoch >= config["num_epochs"]:
            if is_main:
                print(
                    f"Preloaded checkpoint already reached epoch {initial_epoch - 1} "
                    f"(configured num_epochs={config['num_epochs']}). Increase --epochs or use --no-preload."
                )
            return

        for epoch in range(initial_epoch, config["num_epochs"]):
            epoch_start = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.train()
            optimizer.zero_grad(set_to_none=True)

            if is_main:
                batch_iterator = tqdm(
                    train_dataloader,
                    desc=f"Epoch {epoch:02d}/{config['num_epochs'] - 1:02d}",
                    mininterval=2.0,
                )
            else:
                batch_iterator = train_dataloader

            running_loss = 0.0
            local_steps = 0

            for step_idx, batch in enumerate(batch_iterator, start=1):
                encoder_input = batch["encoder_input"].to(device, non_blocking=True)
                decoder_input = batch["decoder_input"].to(device, non_blocking=True)
                encoder_mask = batch["encoder_mask"].to(device, non_blocking=True)
                decoder_mask = batch["decoder_mask"].to(device, non_blocking=True)
                label = batch["label"].to(device, non_blocking=True)

                is_update_step = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
                sync_ctx = model.no_sync() if (is_ddp and not is_update_step) else nullcontext()

                with sync_ctx:
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        proj_output = model(encoder_input, decoder_input, encoder_mask, decoder_mask)
                        raw_loss = loss_fn(proj_output.view(-1, tgt_vocab_size), label.view(-1))
                        loss = raw_loss / grad_accum_steps

                    loss_val = float(raw_loss.item())
                    running_loss += loss_val
                    local_steps += 1
                    scaler.scale(loss).backward()

                if is_update_step:
                    if max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                    if not use_amp or scaler.get_scale() >= scale_before:
                        scheduler.step()

                    global_step += 1

                    if is_main:
                        current_lr = optimizer.param_groups[0]["lr"]
                        batch_iterator.set_postfix(
                            {
                                "loss": f"{loss_val:6.3f}",
                                "avg": f"{running_loss / local_steps:6.3f}",
                                "lr": f"{current_lr:.2e}",
                            }
                        )
                        if use_wandb:
                            wandb.log(
                                {
                                    "train/loss": loss_val,
                                    "train/lr": current_lr,
                                    "global_step": global_step,
                                }
                            )

            # Aggregate global epoch training loss across all GPUs
            if is_ddp:
                stats = torch.tensor([running_loss, float(local_steps)], device=device, dtype=torch.float64)
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                epoch_train_loss = float((stats[0] / stats[1].clamp(min=1.0)).item())
            else:
                epoch_train_loss = running_loss / max(local_steps, 1)

            if is_main:
                print(f"Epoch {epoch:02d} finished | global train loss: {epoch_train_loss:.4f}")
                val_loss = compute_validation_loss(
                    model=raw_model,
                    val_loss_dataloader=val_loss_dataloader,
                    loss_fn=loss_fn,
                    tgt_vocab_size=tgt_vocab_size,
                    device=device,
                    use_amp=use_amp,
                    max_batches=config.get("val_loss_batches", 100),
                )

                run_validation(
                    model=raw_model,
                    validation_ds=val_dataloader,
                    tokenizer_src=tokenizer_src,
                    tokenizer_tgt=tokenizer_tgt,
                    max_len=config["seq_len"],
                    device=device,
                    print_msg=print,
                    global_step=global_step,
                    use_wandb=use_wandb,
                    num_examples=int(config.get("val_examples", 4)),
                    val_loss=val_loss,
                )

                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                # Always save raw_model.state_dict() (no DDP 'module.' prefix) for full portability
                checkpoint_payload = {
                    "epoch": epoch,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "global_step": global_step,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                }

                ckpt_path = get_weights_file_path(config, f"{epoch:02d}")
                torch.save(checkpoint_payload, ckpt_path)
                _rotate_epoch_checkpoints(config, keep_last)

                if is_best:
                    best_ckpt_path = get_weights_file_path(config, "best")
                    torch.save(checkpoint_payload, best_ckpt_path)
                    print(f"Saved new best checkpoint -> {best_ckpt_path} (val_loss={val_loss:.4f})")

            # Time budget: stop cleanly if another epoch would not fit (decision made on rank 0)
            budget_h = config.get("time_budget_hours")
            if budget_h:
                now = time.time()
                epoch_secs = now - epoch_start
                elapsed = now - START_TIME
                stop = torch.tensor(
                    [1 if elapsed + epoch_secs * 1.1 > float(budget_h) * 3600 else 0], device=device
                )
                if is_ddp:
                    dist.broadcast(stop, src=0)
                if is_main:
                    print(
                        f"Epoch took {epoch_secs / 60:.1f} min | elapsed {elapsed / 3600:.2f} h "
                        f"of {float(budget_h):.2f} h budget"
                    )
                if int(stop.item()) == 1:
                    if is_main:
                        print(f"Time budget reached -> stopping after epoch {epoch:02d} (checkpoint saved).")
                    break

            if is_ddp:
                dist.barrier()

        if use_wandb:
            wandb.finish()
    finally:
        cleanup_distributed(is_ddp)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Encoder-Decoder Transformer on EUbookshop EN-RO (Kaggle 2x T4 DDP-ready)"
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with EUbookshop.en-ro.* files")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for weights & tokenizers (default: /kaggle/working on Kaggle)")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Optional directory containing prebuilt tokenizer_en.json & tokenizer_ro.json")
    parser.add_argument("--time-budget-hours", type=float, default=None, help="Stop cleanly after the last epoch that fits in this many hours (e.g. 11.0 on Kaggle)")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-GPU batch_size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad_accum_steps")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate")
    parser.add_argument("--seq-len", type=int, default=None, help="Override seq_len")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset size for quick test runs")
    parser.add_argument("--preload", type=str, default=None, help="Checkpoint to preload: latest, best, epoch (e.g. 03), or full .pt path")
    parser.add_argument("--no-preload", action="store_true", help="Ignore existing checkpoints and start from scratch")
    parser.add_argument("--keep-last", type=int, default=None, help="Number of recent epoch checkpoints to keep (0 = keep all)")
    parser.add_argument("--rebuild-tokenizers", action="store_true", help="Force rebuilding tokenizer_en.json & tokenizer_ro.json")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision (AMP)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    return parser.parse_args()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = parse_args()
    config = get_config()

    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.tokenizer_dir is not None:
        config["tokenizer_dir"] = args.tokenizer_dir
    if args.time_budget_hours is not None:
        config["time_budget_hours"] = args.time_budget_hours
    if args.epochs is not None:
        config["num_epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        config["grad_accum_steps"] = args.grad_accum
    if args.lr is not None:
        config["lr"] = args.lr
    if args.seq_len is not None:
        config["seq_len"] = args.seq_len
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
        config["_num_workers_explicit"] = True
    if args.max_samples is not None:
        config["max_samples"] = args.max_samples
    if args.preload is not None:
        config["preload"] = args.preload
    if args.no_preload:
        config["preload"] = None
    if args.keep_last is not None:
        config["keep_last_checkpoints"] = args.keep_last
    if args.rebuild_tokenizers:
        config["rebuild_tokenizers"] = True
    if args.no_amp:
        config["use_amp"] = False
    if args.wandb:
        if wandb is None:
            print("Warning: --wandb requested, but 'wandb' is not installed. Continuing without wandb.")
        else:
            config["use_wandb"] = True

    train_model(config)
