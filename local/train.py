import argparse
from collections import Counter
import math
from pathlib import Path
import random
import shutil
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from config import (
    get_config,
    get_tokenizer_file_path,
    get_weights_file_path,
    get_weights_folder,
    latest_weights_file_path,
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

    # Corpus BLEU-4 with add-1 smoothing for higher-order n-grams on small validation samples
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
                # Chen & Cherry smoothing1 (+1) for n >= 2 when evaluating small sample sets
                log_prec_sum += math.log((c + 1.0) / (t + 1.0))
        bleu = bp * math.exp(log_prec_sum / max(valid_orders, 1))

    return cer, wer, bleu


def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")

    # Precompute encoder output once and reuse at every decoding step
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

    source_texts = []
    expected = []
    predicted = []

    console_width = shutil.get_terminal_size((80, 20)).columns

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device)  # (1, seq_len)
            encoder_mask = batch["encoder_mask"].to(device)    # (1, 1, 1, seq_len)

            assert encoder_input.size(0) == 1, "Batch size must be 1 for greedy validation decoding"

            model_out = greedy_decode(
                model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device
            )

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            # Compare against tokenized-decoded target as well so punctuation spacing matches WordLevel decoding
            target_decoded = tokenizer_tgt.decode(tokenizer_tgt.encode(target_text).ids)
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().tolist())

            source_texts.append(source_text)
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


def get_all_sentences(ds, lang):
    for item in ds:
        yield item["translation"][lang]


def get_or_build_tokenizer(config, ds, lang, force_rebuild: bool = False):
    tokenizer_path = get_tokenizer_file_path(config, lang)
    if force_rebuild or not tokenizer_path.exists():
        # If max_samples was set for a quick subset run, still train a consistent full-corpus tokenizer
        # when the local data/ corpus exists so saved tokenizers & checkpoints stay compatible across runs.
        tokenizer_ds = ds
        if config.get("max_samples") is not None and config.get("tokenizer_use_full_corpus", True):
            try:
                tokenizer_ds = load_local_parallel_corpus(
                    data_dir=config["data_dir"],
                    src_file=config["src_file"],
                    tgt_file=config["tgt_file"],
                    src_lang=config["lang_src"],
                    tgt_lang=config["lang_tgt"],
                    max_samples=None,
                    ids_file=config.get("ids_file"),
                    clean_corpus=config.get("clean_corpus", True),
                    deduplicate=config.get("deduplicate", True),
                    max_length_ratio=config.get("max_length_ratio", 3.0),
                )
            except FileNotFoundError:
                tokenizer_ds = ds

        print(f"Building WordLevel tokenizer for '{lang}' -> {tokenizer_path} ...")
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(
            vocab_size=config.get("vocab_size", 30000),
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
            min_frequency=config.get("min_frequency", 2),
        )
        tokenizer.train_from_iterator(get_all_sentences(tokenizer_ds, lang), trainer=trainer)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def _build_dataloaders(config, return_val_loss_loader: bool = False):
    lang_src = config["lang_src"]
    lang_tgt = config["lang_tgt"]
    seq_len = config["seq_len"]

    print(
        f"Loading parallel corpus from {config['data_dir']}/"
        f"({config['src_file']}, {config['tgt_file']}) ..."
    )
    ds_raw = load_local_parallel_corpus(
        data_dir=config["data_dir"],
        src_file=config["src_file"],
        tgt_file=config["tgt_file"],
        src_lang=lang_src,
        tgt_lang=lang_tgt,
        max_samples=config.get("max_samples"),
        ids_file=config.get("ids_file"),
        clean_corpus=config.get("clean_corpus", True),
        deduplicate=config.get("deduplicate", True),
        max_length_ratio=config.get("max_length_ratio", 3.0),
    )
    if len(ds_raw) < 2:
        raise ValueError(f"Not enough parallel sentence pairs loaded ({len(ds_raw)}). Check data/ files.")
    print(f"Loaded {len(ds_raw):,} clean parallel sentence pairs.")

    force_rebuild = bool(config.get("rebuild_tokenizers", False))
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, lang_src, force_rebuild=force_rebuild)
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, lang_tgt, force_rebuild=force_rebuild)
    print(
        f"Vocab sizes -> {lang_src}: {tokenizer_src.get_vocab_size():,} | "
        f"{lang_tgt}: {tokenizer_tgt.get_vocab_size():,}"
    )

    # Chunked Rust batch-tokenization keeps peak RAM low (<50 MB overhead instead of ~3 GB on 324k lines)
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
            # Encoder adds [SOS] + [EOS] (+2); Decoder/Label adds [SOS] or [EOS] (+1)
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

    skipped = len(ds_raw) - len(filtered_ds)
    print(
        f"Kept {len(filtered_ds):,} pairs fitting seq_len={seq_len} "
        f"(filtered out {skipped:,} long/empty tokenized pairs)."
    )
    print(f"Max tokenized length -> {lang_src}: {max_len_src} | {lang_tgt}: {max_len_tgt}")

    val_ratio = float(config.get("val_split", 0.05))
    val_ds_size = max(1, int(val_ratio * len(filtered_ds)))
    train_ds_size = len(filtered_ds) - val_ds_size
    generator = torch.Generator().manual_seed(config.get("seed", 42))
    train_ds_raw, val_ds_raw = random_split(filtered_ds, [train_ds_size, val_ds_size], generator=generator)
    print(f"Dataset split -> train: {train_ds_size:,} | val: {val_ds_size:,}")

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len)
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len)

    pin_memory = torch.cuda.is_available()
    num_workers = int(config.get("num_workers", 0))

    train_dataloader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dataloader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )

    if not return_val_loss_loader:
        return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

    val_loss_dataloader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_dataloader, val_dataloader, val_loss_dataloader, tokenizer_src, tokenizer_tgt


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
        # Linear warmup from >0 to 1.0 over warmup_steps, followed by inverse-sqrt decay
        s = max(step + 1, 1)
        if s <= warmup_steps:
            return s / warmup_steps
        return math.sqrt(warmup_steps / s)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _resolve_preload_path(config) -> str | None:
    preload = config.get("preload")
    if not preload:
        return None
    if preload == "latest":
        return latest_weights_file_path(config)
    return get_weights_file_path(config, preload)


def train_model(config):
    set_seed(int(config.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(f"GPU: {torch.cuda.get_device_name(device)} ({vram_gb:.1f} GB VRAM)")

    weights_folder = get_weights_folder(config)
    weights_folder.mkdir(parents=True, exist_ok=True)

    (
        train_dataloader,
        val_dataloader,
        val_loss_dataloader,
        tokenizer_src,
        tokenizer_tgt,
    ) = _build_dataloaders(config, return_val_loss_loader=True)

    src_vocab_size = tokenizer_src.get_vocab_size()
    tgt_vocab_size = tokenizer_tgt.get_vocab_size()

    model = get_model(config, src_vocab_size, tgt_vocab_size).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Encoder-Decoder Transformer parameters: {total_params:,}")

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

    initial_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    model_filename = _resolve_preload_path(config)

    if model_filename and Path(model_filename).exists():
        print(f"Preloading checkpoint: {model_filename}")
        state = torch.load(model_filename, map_location=device, weights_only=False)
        try:
            model.load_state_dict(state["model_state_dict"])
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint {model_filename} does not match current model architecture/vocab. "
                f"Set preload=None (or pass --no-preload) to start fresh.\nOriginal error: {exc}"
            ) from exc

        initial_epoch = int(state["epoch"]) + 1
        if "optimizer_state_dict" in state:
            try:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            except ValueError:
                print("Warning: Optimizer state incompatible; continuing with fresh optimizer state.")
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state and use_amp:
            scaler.load_state_dict(state["scaler_state_dict"])
        global_step = int(state.get("global_step", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        del state
    else:
        print("No checkpoint found to preload, starting training from scratch.")

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer_tgt.token_to_id("[PAD]"),
        label_smoothing=float(config.get("label_smoothing", 0.1)),
    ).to(device)

    use_wandb = bool(config.get("use_wandb", False) and wandb is not None)
    if use_wandb:
        wandb.define_metric("global_step")
        wandb.define_metric("validation/*", step_metric="global_step")
        wandb.define_metric("train/*", step_metric="global_step")

    grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1)))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    num_batches = len(train_dataloader)

    if initial_epoch >= config["num_epochs"]:
        print(
            f"Preloaded checkpoint already reached epoch {initial_epoch - 1} "
            f"(configured num_epochs={config['num_epochs']}). Increase num_epochs or use --no-preload."
        )
        return

    for epoch in range(initial_epoch, config["num_epochs"]):
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch:02d}/{config['num_epochs'] - 1:02d}")
        running_loss = 0.0

        for step_idx, batch in enumerate(batch_iterator, start=1):
            encoder_input = batch["encoder_input"].to(device, non_blocking=True)  # (B, seq_len)
            decoder_input = batch["decoder_input"].to(device, non_blocking=True)  # (B, seq_len)
            encoder_mask = batch["encoder_mask"].to(device, non_blocking=True)    # (B, 1, 1, seq_len)
            decoder_mask = batch["decoder_mask"].to(device, non_blocking=True)    # (B, 1, seq_len, seq_len)
            label = batch["label"].to(device, non_blocking=True)                  # (B, seq_len)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                proj_output = model(encoder_input, decoder_input, encoder_mask, decoder_mask)
                raw_loss = loss_fn(proj_output.view(-1, tgt_vocab_size), label.view(-1))
                loss = raw_loss / grad_accum_steps

            loss_val = float(raw_loss.item())
            running_loss += loss_val
            scaler.scale(loss).backward()

            is_update_step = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
            if is_update_step:
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # Advance LR scheduler only if GradScaler did not skip optimizer.step() due to inf/nan grads
                if not use_amp or scaler.get_scale() >= scale_before:
                    scheduler.step()

                global_step += 1
                current_lr = optimizer.param_groups[0]["lr"]
                batch_iterator.set_postfix(
                    {
                        "loss": f"{loss_val:6.3f}",
                        "avg": f"{running_loss / step_idx:6.3f}",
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

        val_loss = compute_validation_loss(
            model=model,
            val_loss_dataloader=val_loss_dataloader,
            loss_fn=loss_fn,
            tgt_vocab_size=tgt_vocab_size,
            device=device,
            use_amp=use_amp,
            max_batches=config.get("val_loss_batches", 100),
        )

        run_validation(
            model=model,
            validation_ds=val_dataloader,
            tokenizer_src=tokenizer_src,
            tokenizer_tgt=tokenizer_tgt,
            max_len=config["seq_len"],
            device=device,
            print_msg=lambda msg: batch_iterator.write(msg),
            global_step=global_step,
            use_wandb=use_wandb,
            num_examples=int(config.get("val_examples", 4)),
            val_loss=val_loss,
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "global_step": global_step,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        }

        ckpt_path = get_weights_file_path(config, f"{epoch:02d}")
        torch.save(checkpoint_payload, ckpt_path)

        if is_best:
            best_ckpt_path = get_weights_file_path(config, "best")
            torch.save(checkpoint_payload, best_ckpt_path)
            print(f"Saved new best checkpoint -> {best_ckpt_path} (val_loss={val_loss:.4f})")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Encoder-Decoder Transformer on data/EUbookshop EN-RO")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad_accum_steps")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--seq-len", type=int, default=None, help="Override seq_len")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset size for faster experiments")
    parser.add_argument("--preload", type=str, default=None, help="Checkpoint to preload: latest, best, or epoch (e.g. 03)")
    parser.add_argument("--no-preload", action="store_true", help="Ignore existing checkpoints and start from scratch")
    parser.add_argument("--rebuild-tokenizers", action="store_true", help="Force rebuilding tokenizer_en.json & tokenizer_ro.json")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision (AMP)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    return parser.parse_args()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = parse_args()
    config = get_config()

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
    if args.max_samples is not None:
        config["max_samples"] = args.max_samples
    if args.preload is not None:
        config["preload"] = args.preload
    if args.no_preload:
        config["preload"] = None
    if args.rebuild_tokenizers:
        config["rebuild_tokenizers"] = True
    if args.no_amp:
        config["use_amp"] = False
    if args.wandb:
        config["use_wandb"] = True

    if config.get("use_wandb", False):
        if wandb is None:
            print("Warning: use_wandb=True, but 'wandb' is not installed. Continuing without wandb.")
            config["use_wandb"] = False
        else:
            wandb.init(project="pytorch-transformer-en-ro", config=config)

    train_model(config)
