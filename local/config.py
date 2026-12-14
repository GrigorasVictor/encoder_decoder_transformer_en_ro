from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def get_config():
    return {
        # Training hyperparameters (tuned for 6 GB GPU + AMP)
        "batch_size": 16,
        "grad_accum_steps": 2,  # Effective batch size = 32
        "num_epochs": 20,
        "lr": 1e-4,
        "warmup_steps": 1000,
        "max_grad_norm": 1.0,
        "label_smoothing": 0.1,
        # Encoder-Decoder Transformer architecture
        "seq_len": 160,
        "d_model": 512,
        "N": 6,
        "h": 8,
        "dropout": 0.1,
        "d_ff": 2048,
        # Local parallel corpus in ../data/ (OPUS EUbookshop Moses format)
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
        "max_samples": None,  # Set an int (e.g. 50000) for faster subset runs, or None for full corpus
        "num_workers": 0,     # 0 is fastest/safest on Windows without duplicating RAM across spawned workers
        "seed": 42,
        "use_amp": True,
        "use_wandb": False,
        # Checkpoints & artifacts
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",  # "latest", "best", epoch string like "05", or None
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel_en_ro",
    }


def get_tokenizer_file_path(config, lang: str) -> Path:
    return resolve_path(config["tokenizer_file"].format(lang))


def get_weights_folder(config) -> Path:
    return resolve_path(f"{config['datasource']}_{config['model_folder']}")


def get_weights_file_path(config, epoch: str) -> str:
    model_folder = get_weights_folder(config)
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(model_folder / model_filename)


def latest_weights_file_path(config) -> str | None:
    model_folder = get_weights_folder(config)
    if not model_folder.exists():
        return None
    model_filename = f"{config['model_basename']}*.pt"
    weights_files = [
        p for p in model_folder.glob(model_filename)
        if re.search(r"(\d+)$", p.stem) is not None
    ]
    if len(weights_files) == 0:
        return None

    def _epoch_sort_key(path: Path):
        match = re.search(r"(\d+)$", path.stem)
        return (int(match.group(1)) if match else -1, path.name)

    weights_files.sort(key=_epoch_sort_key)
    return str(weights_files[-1])
