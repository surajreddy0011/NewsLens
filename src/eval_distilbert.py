"""
eval_distilbert.py  (Owner: Badrinath Nooka)
--------------------------------------------
Evaluates the saved DistilBERT checkpoint (models/distilbert-agnews, saved after
epoch 1 of fine-tuning, the epoch with the best validation accuracy) on the
untouched AG News test set. No training happens here.

The training log (results/log_distilbert.txt) is parsed so that the epoch-1
validation accuracy and the loss curve are stored with the test metrics.

Device: set NEWSLENS_DEVICE (e.g. "mps" or "cpu"); otherwise config.get_device().
"""
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config as C
from metrics_utils import classification_metrics

CKPT = C.MODEL_DIR / "distilbert-agnews"


def parse_log():
    log = (C.RESULTS_DIR / "log_distilbert.txt").read_text()
    losses = [{"step": int(s), "loss": float(l)} for e, s, l in
              re.findall(r"epoch (\d+) step (\d+)/\d+ loss ([\d.]+)", log) if e == "1"]
    val = [float(v) for v in re.findall(r"== epoch 1 val_acc ([\d.]+)", log)]
    return losses, val


@torch.no_grad()
def main():
    device = C.get_device()
    print("device:", device, flush=True)
    test = pd.read_parquet(C.PROC_DIR / "agnews_test.parquet")
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT).to(device).eval()

    texts, y = test["text"].tolist(), test["label"].values
    logits = []
    t0 = time.time()
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], truncation=True, max_length=C.MAX_LEN, padding=True, return_tensors="pt").to(device)
        logits.append(model(**enc).logits.float().cpu().numpy())
    elapsed = time.time() - t0
    logits = np.concatenate(logits)
    pred = logits.argmax(-1)

    probs = torch.softmax(torch.tensor(logits), -1).numpy()
    wrong = np.where(pred != y)[0]
    worst = wrong[np.argsort(-probs[wrong].max(-1))][:25]
    errors = [{"text": texts[i][:300], "true": C.AG_LABELS[y[i]], "pred": C.AG_LABELS[pred[i]],
               "conf": round(float(probs[i].max()), 3)} for i in worst]
    (C.RESULTS_DIR / "distilbert_errors.json").write_text(json.dumps(errors, indent=2))

    losses, val = parse_log()
    classification_metrics(
        y, pred, "DistilBERT (20k, 1 epoch)",
        {"train_size": C.CLS_TRAIN_SUBSET, "epochs_trained": 1, "train_steps": len(losses) and 625,
         "val_acc_epoch1": val[0] if val else None, "loss_curve": losses,
         "inference_ms_per_article": round(elapsed / len(texts) * 1000, 3),
         "eval_device": str(device), "test_articles": len(texts),
         "parameters": int(sum(p.numel() for p in model.parameters()))})


if __name__ == "__main__":
    main()
