from itertools import zip_longest
from pathlib import Path
import re
import warnings

import torch
from torch.utils.data import Dataset

from config import resolve_path

# Normalize legacy Romanian cedilla diacritics (ş/ţ) to standard comma-below (ș/ț) and non-breaking spaces
_RO_NORMALIZE_MAP = str.maketrans({
    "ş": "ș",
    "ţ": "ț",
    "Ş": "Ș",
    "Ţ": "Ț",
    "\u00a0": " ",
    "\u202f": " ",
})

_SPACE_NORMALIZE_MAP = str.maketrans({
    "\u00a0": " ",
    "\u202f": " ",
})

# Matches corrupted PDF extraction characters (control chars & Private Use Area glyphs like \uf000)
_CORRUPT_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ue000-\uf8ff\ufffd]")
_MULTI_SPACE_RE = re.compile(r" {2,}")


def causal_mask(size: int) -> torch.Tensor:
    return torch.tril(torch.ones((1, size, size), dtype=torch.bool))


def _normalize_line(text: str, lang: str, clean: bool) -> str:
    text = text.strip()
    if not text or not clean:
        return text
    table = _RO_NORMALIZE_MAP if lang == "ro" else _SPACE_NORMALIZE_MAP
    text = text.translate(table)
    if "  " in text:
        text = _MULTI_SPACE_RE.sub(" ", text)
    return text


def load_local_parallel_corpus(
    data_dir: str | Path,
    src_file: str,
    tgt_file: str,
    src_lang: str,
    tgt_lang: str,
    max_samples: int | None = None,
    ids_file: str | None = None,
    clean_corpus: bool = True,
    deduplicate: bool = True,
    max_length_ratio: float | None = 3.0,
    verbose: bool = True,
) -> list[dict]:
    base_dir = resolve_path(data_dir)
    src_path = base_dir / src_file
    tgt_path = base_dir / tgt_file
    ids_path = (base_dir / ids_file) if ids_file else None

    if not src_path.exists():
        raise FileNotFoundError(f"Source corpus file not found: {src_path}")
    if not tgt_path.exists():
        raise FileNotFoundError(f"Target corpus file not found: {tgt_path}")
    if ids_path is not None and not ids_path.exists():
        warnings.warn(f"Alignment IDs file not found at {ids_path}; continuing without .ids check.")
        ids_path = None

    pairs: list[dict] = []
    seen_pairs: set[tuple[str, str]] | None = set() if deduplicate else None

    skipped_empty_or_unaligned = 0
    skipped_corrupt = 0
    skipped_ratio = 0
    skipped_duplicates = 0
    line_mismatch = False

    f_ids = open(ids_path, "r", encoding="utf-8") if ids_path is not None else None
    try:
        with open(src_path, "r", encoding="utf-8") as f_src, open(tgt_path, "r", encoding="utf-8") as f_tgt:
            iterator = (
                zip_longest(f_src, f_tgt, f_ids, fillvalue=None)
                if f_ids is not None
                else ((s, t, "") for s, t in zip_longest(f_src, f_tgt, fillvalue=None))
            )

            for src_line, tgt_line, ids_line in iterator:
                if src_line is None or tgt_line is None or (f_ids is not None and ids_line is None):
                    line_mismatch = True
                    break

                # Verify OPUS .ids alignment spans (format: src_doc \t tgt_doc \t src_span \t tgt_span)
                if f_ids is not None:
                    ids_parts = ids_line.rstrip("\r\n").split("\t")
                    if len(ids_parts) >= 4 and (not ids_parts[2].strip() or not ids_parts[3].strip()):
                        skipped_empty_or_unaligned += 1
                        continue

                src_text = _normalize_line(src_line, src_lang, clean_corpus)
                tgt_text = _normalize_line(tgt_line, tgt_lang, clean_corpus)

                if not src_text or not tgt_text:
                    skipped_empty_or_unaligned += 1
                    continue

                if clean_corpus:
                    if _CORRUPT_CHARS_RE.search(src_text) or _CORRUPT_CHARS_RE.search(tgt_text):
                        skipped_corrupt += 1
                        continue

                    if max_length_ratio is not None and max_length_ratio > 0:
                        src_words = src_text.count(" ") + 1
                        tgt_words = tgt_text.count(" ") + 1
                        min_w = min(src_words, tgt_words)
                        max_w = max(src_words, tgt_words)
                        if max_w > max_length_ratio * min_w + 8:
                            skipped_ratio += 1
                            continue

                if seen_pairs is not None:
                    pair_key = (src_text, tgt_text)
                    if pair_key in seen_pairs:
                        skipped_duplicates += 1
                        continue
                    seen_pairs.add(pair_key)

                pairs.append(
                    {
                        "translation": {
                            src_lang: src_text,
                            tgt_lang: tgt_text,
                        }
                    }
                )

                if max_samples is not None and len(pairs) >= max_samples:
                    break
    finally:
        if f_ids is not None:
            f_ids.close()

    if line_mismatch:
        warnings.warn("Parallel corpus files in data/ have mismatched line counts; stopped at shortest file.")

    total_skipped = skipped_empty_or_unaligned + skipped_corrupt + skipped_ratio + skipped_duplicates
    if verbose and total_skipped > 0:
        print(
            f"Corpus filter summary -> kept: {len(pairs):,} | "
            f"duplicates: {skipped_duplicates:,} | misaligned_ratio: {skipped_ratio:,} | "
            f"corrupt_chars: {skipped_corrupt:,} | empty/unaligned: {skipped_empty_or_unaligned:,}"
        )

    return pairs


class BilingualDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang: str, tgt_lang: str, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        self.src_sos_id = tokenizer_src.token_to_id("[SOS]")
        self.src_eos_id = tokenizer_src.token_to_id("[EOS]")
        self.src_pad_id = tokenizer_src.token_to_id("[PAD]")

        self.tgt_sos_id = tokenizer_tgt.token_to_id("[SOS]")
        self.tgt_eos_id = tokenizer_tgt.token_to_id("[EOS]")
        self.tgt_pad_id = tokenizer_tgt.token_to_id("[PAD]")

        if None in (
            self.src_sos_id,
            self.src_eos_id,
            self.src_pad_id,
            self.tgt_sos_id,
            self.tgt_eos_id,
            self.tgt_pad_id,
        ):
            raise ValueError("Tokenizers must define [SOS], [EOS], and [PAD] special tokens.")

        # Precompute (1, seq_len, seq_len) causal mask once instead of rebuilding per sample
        self._causal_mask = causal_mask(seq_len)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair["translation"][self.src_lang]
        tgt_text = src_target_pair["translation"][self.tgt_lang]

        enc_input_tokens = src_target_pair.get("src_ids")
        if enc_input_tokens is None:
            enc_input_tokens = self.tokenizer_src.encode(src_text).ids

        dec_input_tokens = src_target_pair.get("tgt_ids")
        if dec_input_tokens is None:
            dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        enc_len = len(enc_input_tokens)
        dec_len = len(dec_input_tokens)

        # Account for [SOS] and [EOS] in encoder (+2), and [SOS] or [EOS] in decoder/label (+1)
        if enc_len + 2 > self.seq_len or dec_len + 1 > self.seq_len:
            raise ValueError(
                f"Sentence is too long for configured seq_len={self.seq_len} "
                f"(src={enc_len}, tgt={dec_len})."
            )

        # [SOS] + source + [EOS] + [PAD]...
        encoder_input = torch.full((self.seq_len,), self.src_pad_id, dtype=torch.int64)
        encoder_input[0] = self.src_sos_id
        if enc_len > 0:
            encoder_input[1 : 1 + enc_len] = torch.tensor(enc_input_tokens, dtype=torch.int64)
        encoder_input[1 + enc_len] = self.src_eos_id

        # [SOS] + target + [PAD]... and target + [EOS] + [PAD]...
        decoder_input = torch.full((self.seq_len,), self.tgt_pad_id, dtype=torch.int64)
        label = torch.full((self.seq_len,), self.tgt_pad_id, dtype=torch.int64)
        decoder_input[0] = self.tgt_sos_id
        if dec_len > 0:
            tgt_tensor = torch.tensor(dec_input_tokens, dtype=torch.int64)
            decoder_input[1 : 1 + dec_len] = tgt_tensor
            label[:dec_len] = tgt_tensor
        label[dec_len] = self.tgt_eos_id

        encoder_mask = (encoder_input != self.src_pad_id).unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len) bool
        decoder_mask = (decoder_input != self.tgt_pad_id).unsqueeze(0) & self._causal_mask  # (1, seq_len, seq_len) bool

        return {
            "encoder_input": encoder_input,  # (seq_len,)
            "decoder_input": decoder_input,  # (seq_len,)
            "encoder_mask": encoder_mask,    # (1, 1, seq_len)
            "decoder_mask": decoder_mask,    # (1, seq_len, seq_len)
            "label": label,                  # (seq_len,)
            "src_text": src_text,
            "tgt_text": tgt_text,
        }
