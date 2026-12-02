"""
eval_qa_retrieval.py  (Owner: Preetham)
---------------------------------------
Part A - Extractive Question Answering
    Two transformer readers are evaluated on SQuAD v1.1 validation questions
    with the official Exact-Match (EM) and token-level F1 metrics.

Part B - Semantic news retrieval ("find related stories")
    The AG News test set (7.6k articles) is indexed with
        (i)  TF-IDF sparse vectors           (lexical baseline)
        (ii) all-MiniLM-L6-v2 dense vectors   (Sentence-BERT)
    Each article is used as a query; we report Precision@5, Precision@10 and
    MRR, where a retrieved article is "relevant" if it shares the query's topic.
"""
import json
import time

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from qa_reader import ExtractiveQA

import config as C


# --------------------------------------------------------------------------
# Part A: QA
# --------------------------------------------------------------------------
def eval_qa(device):
    squad = load_dataset(C.SQUAD_ID, split="validation").shuffle(seed=C.SEED).select(range(C.QA_EVAL_N))
    metric = evaluate.load("squad")
    refs = [{"id": ex["id"], "answers": ex["answers"]} for ex in squad]
    results = []
    for name, mid in C.QA_MODELS.items():
        qa = ExtractiveQA(mid, device)
        t0 = time.time()
        outs = qa(squad["question"], squad["context"], batch_size=16)
        elapsed = time.time() - t0
        preds = [{"id": ex["id"], "prediction_text": o["answer"]} for ex, o in zip(squad, outs)]
        m = metric.compute(predictions=preds, references=refs)
        res = {"model": name, "hf_id": mid, "exact_match": round(m["exact_match"], 2),
               "f1": round(m["f1"], 2), "ms_per_question": round(elapsed / len(squad) * 1000, 1),
               "parameters": int(qa.n_params),
               "n_questions": len(squad)}
        print(json.dumps(res), flush=True)
        results.append(res)
        del qa
    return results


# --------------------------------------------------------------------------
# Part B: retrieval
# --------------------------------------------------------------------------
def retrieval_scores(emb: np.ndarray, labels: np.ndarray, ks=(5, 10)):
    """emb rows must be L2-normalised; returns P@k and MRR (self-match excluded)."""
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    order = np.argsort(-sims, axis=1)[:, :50]
    rel = labels[order] == labels[:, None]
    out = {f"P@{k}": round(float(rel[:, :k].mean()), 4) for k in ks}
    first = np.argmax(rel, axis=1)
    out["MRR"] = round(float(np.mean(np.where(rel.any(1), 1.0 / (first + 1), 0.0))), 4)
    return out


def eval_retrieval():
    test = pd.read_parquet(C.PROC_DIR / "agnews_test.parquet")
    texts, labels = test["text"].tolist(), test["label"].values
    results = []

    t0 = time.time()
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(texts)
    tf_dense = tf.toarray().astype(np.float32)
    tf_dense /= np.linalg.norm(tf_dense, axis=1, keepdims=True) + 1e-9
    results.append({"model": "TF-IDF cosine", **retrieval_scores(tf_dense, labels),
                    "index_time_s": round(time.time() - t0, 1)})
    del tf_dense

    t0 = time.time()
    enc = SentenceTransformer(C.EMBED_MODEL, device=str(C.get_device()))
    emb = enc.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    results.append({"model": "MiniLM-L6 (SBERT)", **retrieval_scores(emb, labels),
                    "index_time_s": round(time.time() - t0, 1)})
    np.save(C.MODEL_DIR / "agnews_test_minilm.npy", emb)   # reused by the demo app
    for r in results:
        print(json.dumps(r))
    return results


def main():
    C.set_seed()
    device = C.get_device()
    out = {"qa": eval_qa(device), "retrieval": eval_retrieval()}
    with open(C.RESULTS_DIR / "qa_retrieval_results.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
