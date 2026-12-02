"""
config.py
---------
Central configuration for the NewsLens project.

Every script imports paths, model names and hyper-parameters from here so that
experiments are reproducible and can be changed in one place.
"""
from pathlib import Path
import random

import numpy as np

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

for _d in (RAW_DIR, PROC_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Datasets (all public, downloaded from the Hugging Face Hub)
# --------------------------------------------------------------------------
AG_NEWS_ID = "fancyzhx/ag_news"            # 120k train / 7.6k test news articles
CNN_DM_ID = "abisee/cnn_dailymail"          # news articles + human highlights
CNN_DM_CONFIG = "3.0.0"
CONLL_ID = "eriktks/conll2003"              # gold NER annotations (Reuters news)
SQUAD_ID = "rajpurkar/squad"                # extractive QA benchmark

AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
CLS_BASE_MODEL = "distilbert-base-uncased"              # fine-tuned by us
NER_MODELS = {
    "BERT-base-NER": "dslim/bert-base-NER",
    "DistilBERT-NER": "dslim/distilbert-NER",
}
SUM_MODELS = {
    "T5-small": "google-t5/t5-small",
    "DistilBART-CNN-6-6": "sshleifer/distilbart-cnn-6-6",
}
QA_MODELS = {
    "DistilBERT-SQuAD": "distilbert/distilbert-base-cased-distilled-squad",
    "TinyRoBERTa-SQuAD2": "deepset/tinyroberta-squad2",
}
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# Hyper-parameters
# --------------------------------------------------------------------------
SEED = 42
MAX_LEN = 96                 # max WordPiece tokens per article (covers >99% of AG News)
CLS_TRAIN_SUBSET = 20000     # articles used to fine-tune DistilBERT (CPU compute budget)
CLS_VAL_SIZE = 5000          # held-out validation articles carved out of train
BERT_EPOCHS = 2
BERT_BATCH = 32
BERT_LR = 5e-5
LSTM_EPOCHS = 3
LSTM_BATCH = 128
LSTM_VOCAB = 30000
LSTM_EMB = 128
LSTM_HIDDEN = 128
SUM_EVAL_N = 100             # CNN/DM test articles used for ROUGE
NER_EVAL_N = 1000            # CoNLL-2003 test sentences used for seqeval
QA_EVAL_N = 1000             # SQuAD validation questions used for EM/F1


def set_seed(seed: int = SEED) -> None:
    """Seed python, numpy and torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    """Return the best available torch device (Apple-Silicon MPS, CUDA, or CPU).

    Override with the NEWSLENS_DEVICE environment variable (e.g. "cpu").
    Recent PyTorch MPS kernels call Metal APIs that only exist on macOS 15+,
    so on macOS 14 and older we fall back to the CPU to avoid a hard crash.
    """
    import os
    import platform
    import torch
    if os.environ.get("NEWSLENS_DEVICE"):
        return torch.device(os.environ["NEWSLENS_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    mac_major = int((platform.mac_ver()[0] or "0").split(".")[0])
    if torch.backends.mps.is_available() and mac_major >= 15:
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
