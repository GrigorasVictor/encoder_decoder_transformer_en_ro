from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent
KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_WORKING_ROOT = Path("/kaggle/working")


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _default_output_dir() -> str:
    if KAGGLE_WORKING_ROOT.exists():
        return str(KAGGLE_WORKING_ROOT)
    return str(PROJECT_ROOT)


def get_config():
    return {
        # Training hyperparameters (tuned for 2x NVIDIA T4 16 GB + AMP + DDP)
        "batch_size": 32,          # Per GPU -> effective global batch size = 64 on 2x T4
        "grad_accum_steps": 1,
        "num_epochs": 20,
        "time_budget_hours": None,  # e.g. 11.0 on Kaggle: stops cleanly before the 12h session limit
        "lr": 2e-4,                # Scaled for global batch size 64 (Pre-LN Transformer + AdamW)
        "warmup_steps": 1000,
        "max_grad_norm": 1.0,
        "label_smoothing": 0.1,
        # Encoder-Decoder Transformer architecture (compatible with local/ checkpoints)
        "seq_len": 160,
        "d_model": 512,
        "N": 6,
        "h": 8,
        "dropout": 0.1,
        "d_ff": 2048,
        # Parallel corpus (auto-discovers inside /kaggle/input/ when running on Kaggle)
        "datasource": "EUbookshop",
        "data_dir": "../data",
        "src_file": "EUbookshop.en-ro.en",
        "tgt_file": "EUbookshop.en-ro.ro",
        "ids_file": "EUbookshop.en-ro.ids",
        "lang_src": "en",
        "lang_tgt": "ro",
        "clean_corpus": True,
        "deduplicate": True,
        "max_length_ratio": 3.0,
        # Tokenizer & split settings
        "vocab_size": 30000,
        "min_frequency": 2,
        "tokenizer_use_full_corpus": True,
        "val_split": 0.05,
        "val_loss_batches": 100,
        "val_examples": 4,
        "max_samples": None,       # Set an int (e.g. 50000) for faster test runs, or None for full corpus
        "num_workers": 2,          # Linux on Kaggle supports multiprocessing DataLoader workers cleanly
        "seed": 42,
        "use_amp": True,           # FP16 Tensor Cores on NVIDIA T4
        "use_wandb": False,
        # Checkpoints & artifacts (written to /kaggle/working on Kaggle)
        "output_dir": _default_output_dir(),
        "tokenizer_dir": None,     # Optional read-only dir (e.g. previous Kaggle run) to reuse tokenizers
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",       # "latest", "best", epoch string like "05", explicit .pt path, or None
        "keep_last_checkpoints": 2,  # Keeps disk usage under ~3.5 GB (well below Kaggle's 20 GB limit)
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel_en_ro",
    }


def resolve_data_dir(config) -> Path:
    raw = Path(config["data_dir"])
    src_file = config["src_file"]

    candidates = [raw] if raw.is_absolute() else [raw.resolve(), (PROJECT_ROOT / raw).resolve()]
    for candidate in candidates:
        if (candidate / src_file).exists():
            return candidate

    # Auto-discover uploaded Kaggle dataset containing src_file (depth 0..3 under /kaggle/input)
    if KAGGLE_INPUT_ROOT.exists():
        for pattern in (src_file, f"*/{src_file}", f"*/*/{src_file}", f"*/*/*/{src_file}"):
            matches = sorted(KAGGLE_INPUT_ROOT.glob(pattern))
            if matches:
                return matches[0].parent

    return candidates[0]


def get_output_dir(config) -> Path:
    return resolve_path(config.get("output_dir") or _default_output_dir())


def get_tokenizer_file_path(config, lang: str) -> Path:
    filename = config["tokenizer_file"].format(lang)
    path = Path(filename)
    if path.is_absolute():
        return path
    base = resolve_path(config["tokenizer_dir"]) if config.get("tokenizer_dir") else get_output_dir(config)
    return base / filename


def get_weights_folder(config) -> Path:
    return get_output_dir(config) / f"{config['datasource']}_{config['model_folder']}"


def get_weights_file_path(config, epoch: str) -> str:
    model_folder = get_weights_folder(config)
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(model_folder / model_filename)


def list_epoch_weight_files(config) -> list[Path]:
    model_folder = get_weights_folder(config)
    if not model_folder.exists():
        return []
    model_filename = f"{config['model_basename']}*.pt"
    weights_files = [
        p for p in model_folder.glob(model_filename)
        if re.search(r"(\d+)$", p.stem) is not None
    ]

    def _epoch_sort_key(path: Path):
        match = re.search(r"(\d+)$", path.stem)
        return (int(match.group(1)) if match else -1, path.name)

    weights_files.sort(key=_epoch_sort_key)
    return weights_files


def latest_weights_file_path(config) -> str | None:
    weights_files = list_epoch_weight_files(config)
    if not weights_files:
        return None
    return str(weights_files[-1])
