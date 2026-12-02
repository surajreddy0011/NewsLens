"""
train_baselines.py  (Owner: Badrinath Nooka)
--------------------------------------------
Two non-transformer baselines for news topic classification:

  (a) TF-IDF (word uni+bi-grams) + multinomial Logistic Regression
  (b) BiLSTM with learned word embeddings and max-pooling over time

Both are trained twice: on the SAME 20k-article subset used to fine-tune
DistilBERT (fair comparison) and on the FULL training set (upper bound for
classical models). Results are written to results/cls_*.json.
"""
import pickle
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

import config as C
from metrics_utils import classification_metrics

TOKEN_RE = re.compile(r"[a-z0-9']+")


def load_splits():
    tr = pd.read_parquet(C.PROC_DIR / "agnews_train.parquet")
    va = pd.read_parquet(C.PROC_DIR / "agnews_val.parquet")
    te = pd.read_parquet(C.PROC_DIR / "agnews_test.parquet")
    return tr, va, te


# ==========================================================================
# (a) TF-IDF + Logistic Regression
# ==========================================================================
def run_tfidf(train, test, tag):
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                          sublinear_tf=True, stop_words="english")
    Xtr = vec.fit_transform(train["text"])
    Xte = vec.transform(test["text"])
    clf = LogisticRegression(C=4.0, max_iter=1000)
    clf.fit(Xtr, train["label"])
    train_time = time.time() - t0
    t1 = time.time()
    pred = clf.predict(Xte)
    infer_ms = (time.time() - t1) / len(test) * 1000
    if tag == "full":   # keep the full model for the demo app / retrieval baseline
        with open(C.MODEL_DIR / "tfidf_lr.pkl", "wb") as fh:
            pickle.dump({"vectorizer": vec, "clf": clf}, fh)
    return classification_metrics(
        test["label"].values, pred, f"TF-IDF+LR ({tag})",
        {"train_size": len(train), "train_time_s": round(train_time, 1),
         "inference_ms_per_article": round(infer_ms, 4),
         "parameters": int(clf.coef_.size + clf.intercept_.size)})


# ==========================================================================
# (b) BiLSTM classifier
# ==========================================================================
def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, size):
    cnt = Counter(tok for t in texts for tok in tokenize(t))
    itos = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(size - 2)]
    return {w: i for i, w in enumerate(itos)}


def encode(texts, vocab, max_len=C.MAX_LEN):
    out = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, 1) for tok in tokenize(t)][:max_len]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)


class BiLSTMClassifier(nn.Module):
    """Embedding -> 1-layer BiLSTM -> max-pool over time -> dropout -> linear."""

    def __init__(self, vocab_size, emb=C.LSTM_EMB, hidden=C.LSTM_HIDDEN, n_cls=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * hidden, n_cls)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)                     # ignore padding when pooling
        h, _ = self.lstm(self.emb(x))
        h = h.masked_fill(~mask, -1e4)
        pooled = h.max(dim=1).values
        return self.fc(self.drop(pooled))


def run_bilstm(train, val, test, tag):
    C.set_seed()
    device = C.get_device()
    vocab = build_vocab(train["text"], C.LSTM_VOCAB)
    Xtr, Xva, Xte = (encode(d["text"].tolist(), vocab) for d in (train, val, test))
    ytr = torch.tensor(train["label"].values)
    model = BiLSTMClassifier(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=C.LSTM_BATCH, shuffle=True)

    def predict(X):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                preds.append(model(X[i:i + 512].to(device)).argmax(-1).cpu())
        return torch.cat(preds).numpy()

    history = []
    best_acc, best_state = 0.0, None
    t0 = time.time()
    for ep in range(C.LSTM_EPOCHS):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        val_acc = float((predict(Xva) == val["label"].values).mean())
        history.append({"epoch": ep + 1, "train_loss": total / len(Xtr), "val_acc": val_acc})
        print(f"[BiLSTM {tag}] epoch {ep+1} loss={total/len(Xtr):.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:   # early-stopping style checkpoint selection
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    t1 = time.time()
    pred = predict(Xte)
    infer_ms = (time.time() - t1) / len(test) * 1000
    n_params = sum(p.numel() for p in model.parameters())
    return classification_metrics(
        test["label"].values, pred, f"BiLSTM ({tag})",
        {"train_size": len(train), "train_time_s": round(train_time, 1),
         "inference_ms_per_article": round(infer_ms, 4), "parameters": int(n_params),
         "history": history})


def main():
    C.set_seed()
    train, val, test = load_splits()
    subset = train.sample(n=C.CLS_TRAIN_SUBSET, random_state=C.SEED)
    for tag, tr in (("20k", subset), ("full", train)):
        run_tfidf(tr, test, tag)
        run_bilstm(tr, val, test, tag)


if __name__ == "__main__":
    main()
