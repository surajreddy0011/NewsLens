"""
train_transformer.py  (Owner: Badrinath Nooka)
----------------------------------------------
Fine-tunes DistilBERT (distilbert-base-uncased, 66M parameters) for 4-way news
topic classification on AG News.

Model: DistilBERT encoder -> [CLS] representation -> pre-classifier (768->768,
ReLU) -> dropout -> linear (768->4). All layers are updated (full fine-tuning).

Training: AdamW (lr 5e-5, weight-decay 0.01), linear warm-up for 10% of steps
then linear decay, cross-entropy loss, batch 32, 2 epochs, max 96 tokens,
gradient clipping at 1.0. Batches are length-bucketed (articles of similar
length are grouped) which cuts padding and makes CPU training ~2x faster. The checkpoint with the best validation accuracy is
kept and evaluated once on the untouched 7,600-article test set.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import config as C
from metrics_utils import classification_metrics

OUT_DIR = C.MODEL_DIR / "distilbert-agnews"


class NewsDataset(Dataset):
    def __init__(self, df, tok):
        self.enc = tok(df["text"].tolist(), truncation=True, max_length=C.MAX_LEN)
        self.labels = df["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class BucketBatchSampler:
    """Shuffle, then sort inside 'mega-batches' of 50 batches by length, so each
    batch holds articles of similar length (less padding), while batch order
    stays random from epoch to epoch."""

    def __init__(self, lengths, batch_size, mega=50, seed=C.SEED):
        self.lengths, self.bs, self.mega = np.asarray(lengths), batch_size, mega
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        idx = self.rng.permutation(len(self.lengths))
        chunk = self.bs * self.mega
        batches = []
        for i in range(0, len(idx), chunk):
            part = idx[i:i + chunk]
            part = part[np.argsort(self.lengths[part])]
            batches += [part[j:j + self.bs].tolist() for j in range(0, len(part), self.bs)]
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs


def make_collate(tok):
    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch])
        padded = tok.pad(batch, return_tensors="pt")      # dynamic padding per batch
        padded["labels"] = labels
        return padded
    return collate


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    for batch in loader:
        labels_all.append(batch.pop("labels").numpy())
        batch = {k: v.to(device) for k, v in batch.items()}
        logits_all.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def main():
    C.set_seed()
    device = C.get_device()
    print("device:", device)
    train = pd.read_parquet(C.PROC_DIR / "agnews_train.parquet").sample(
        n=C.CLS_TRAIN_SUBSET, random_state=C.SEED)
    val = pd.read_parquet(C.PROC_DIR / "agnews_val.parquet")
    test = pd.read_parquet(C.PROC_DIR / "agnews_test.parquet")

    tok = AutoTokenizer.from_pretrained(C.CLS_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        C.CLS_BASE_MODEL, num_labels=4,
        id2label=dict(enumerate(C.AG_LABELS)), label2id={l: i for i, l in enumerate(C.AG_LABELS)},
    ).to(device)

    collate = make_collate(tok)
    tr_ds = NewsDataset(train, tok)
    tr_lens = [len(x) for x in tr_ds.enc["input_ids"]]
    tr_loader = DataLoader(tr_ds, batch_sampler=BucketBatchSampler(tr_lens, C.BERT_BATCH), collate_fn=collate)
    va_loader = DataLoader(NewsDataset(val, tok), batch_size=128, collate_fn=collate)
    te_loader = DataLoader(NewsDataset(test, tok), batch_size=128, collate_fn=collate)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=C.BERT_LR)
    total_steps = len(tr_loader) * C.BERT_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    history, step_losses = [], []
    best_acc = 0.0
    t0 = time.time()
    for ep in range(C.BERT_EPOCHS):
        model.train()
        running = 0.0
        for step, batch in enumerate(tr_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                step_losses.append({"step": ep * len(tr_loader) + step, "loss": running / 50})
                print(f"epoch {ep+1} step {step}/{len(tr_loader)} loss {running/50:.4f} "
                      f"elapsed {time.time()-t0:.0f}s", flush=True)
                running = 0.0
        logits, y = predict(model, va_loader, device)
        val_acc = float((logits.argmax(-1) == y).mean())
        history.append({"epoch": ep + 1, "val_acc": val_acc})
        print(f"== epoch {ep+1} val_acc {val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)
    train_time = time.time() - t0

    # ---- final test evaluation with the best checkpoint --------------------
    model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    t1 = time.time()
    logits, y = predict(model, te_loader, device)
    infer_ms = (time.time() - t1) / len(test) * 1000
    pred = logits.argmax(-1)
    # error analysis: keep the 25 most confident mistakes for the report
    probs = torch.softmax(torch.tensor(logits), -1).numpy()
    wrong = np.where(pred != y)[0]
    worst = wrong[np.argsort(-probs[wrong].max(-1))][:25]
    errors = [{"text": test["text"].iloc[i][:300], "true": C.AG_LABELS[y[i]],
               "pred": C.AG_LABELS[pred[i]], "conf": round(float(probs[i].max()), 3)} for i in worst]
    with open(C.RESULTS_DIR / "distilbert_errors.json", "w") as fh:
        json.dump(errors, fh, indent=2)

    classification_metrics(
        y, pred, "DistilBERT (20k)",
        {"train_size": len(train), "train_time_s": round(train_time, 1),
         "inference_ms_per_article": round(infer_ms, 4),
         "parameters": int(sum(p.numel() for p in model.parameters())),
         "history": history, "loss_curve": step_losses, "device": str(device)})


if __name__ == "__main__":
    main()
