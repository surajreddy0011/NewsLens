"""
summarizers.py  (Owner: Madhu Karishma)
---------------------------------------
Extractive and abstractive summarizers used by both the evaluation script and
the NewsLens pipeline.

  * lead_k      : first-k sentences (strong news baseline, "inverted pyramid")
  * textrank    : graph-based extractive ranking (TextRank algorithm) on a
                  TF-IDF cosine-similarity sentence graph, ranked with PageRank
  * Abstractive : any seq2seq Hugging Face model (T5-small, DistilBART-CNN)
"""
import re

import networkx as nx
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def split_sentences(text: str):
    return [s.strip() for s in SENT_RE.split(text) if len(s.split()) >= 3]


def lead_k(text: str, k: int = 3) -> str:
    return " ".join(split_sentences(text)[:k])


def textrank(text: str, k: int = 3) -> str:
    sents = split_sentences(text)
    if len(sents) <= k:
        return " ".join(sents)
    tfidf = TfidfVectorizer(stop_words="english").fit_transform(sents)
    sim = (tfidf @ tfidf.T).toarray()
    np.fill_diagonal(sim, 0.0)
    scores = nx.pagerank(nx.from_numpy_array(sim))
    top = sorted(sorted(scores, key=scores.get, reverse=True)[:k])   # keep original order
    return " ".join(sents[i] for i in top)


class AbstractiveSummarizer:
    """Thin wrapper around a seq2seq model with beam-search decoding."""

    def __init__(self, model_id: str, device):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.prefix = "summarize: " if "t5" in model_id.lower() else ""

    @torch.no_grad()
    def __call__(self, texts, max_new_tokens=90, min_new_tokens=20, num_beams=4):
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tok([self.prefix + t for t in texts], truncation=True, max_length=512,
                       padding=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                                  num_beams=num_beams, no_repeat_ngram_size=3, length_penalty=1.0,
                                  early_stopping=True)
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]
