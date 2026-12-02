"""
pipeline.py  (Owner: Suraj Sirikonda - integration)
---------------------------------------------------
The NewsLens orchestrator. Given a raw news article it runs five NLP stages
and returns one structured "news brief":

    1. Cleaning          -> data_prep.clean_text
    2. Topic             -> fine-tuned DistilBERT (our model)
    3. Entities          -> BERT-base-NER (token classification)
    4. Summary           -> DistilBART-CNN (abstractive) with Lead-3 fallback
    5. Related stories   -> MiniLM sentence embeddings + cosine similarity
    6. Q&A               -> TinyRoBERTa-SQuAD2 extractive reader over the article

Models are loaded lazily, so the first call to each stage is slower.
"""
from collections import defaultdict
from functools import cached_property

import numpy as np
import pandas as pd
import torch
from transformers import pipeline as hf_pipeline

import config as C
from data_prep import clean_text
from summarizers import AbstractiveSummarizer, lead_k


class NewsLens:
    def __init__(self, summarizer_id: str = C.SUM_MODELS["DistilBART-CNN-6-6"]):
        self.device = C.get_device()
        self.summarizer_id = summarizer_id

    # ---------------------------------------------------------------- models
    @cached_property
    def classifier(self):
        path = C.MODEL_DIR / "distilbert-agnews"
        return hf_pipeline("text-classification", model=str(path), tokenizer=str(path),
                           device=self.device, top_k=None, truncation=True, max_length=C.MAX_LEN)

    @cached_property
    def ner(self):
        mid = C.NER_MODELS["BERT-base-NER"]
        return hf_pipeline("token-classification", model=mid, tokenizer=mid,
                           aggregation_strategy="simple", device=self.device)

    @cached_property
    def summarizer(self):
        return AbstractiveSummarizer(self.summarizer_id, self.device)

    @cached_property
    def qa(self):
        from qa_reader import ExtractiveQA
        return ExtractiveQA(C.QA_MODELS["TinyRoBERTa-SQuAD2"], self.device)   # best EM/F1 in our evaluation

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(C.EMBED_MODEL, device=str(self.device))

    @cached_property
    def corpus(self):
        """AG News test articles + their pre-computed MiniLM embeddings (built by eval_qa_retrieval.py)."""
        df = pd.read_parquet(C.PROC_DIR / "agnews_test.parquet")
        path = C.MODEL_DIR / "agnews_test_minilm.npy"
        if path.exists():
            emb = np.load(path)
        else:
            emb = self.encoder.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True)
            np.save(path, emb)
        return df, emb

    # ---------------------------------------------------------------- stages
    def classify(self, text):
        scores = self.classifier(text)[0]
        return {s["label"]: round(float(s["score"]), 4) for s in sorted(scores, key=lambda s: -s["score"])}

    def entities(self, text):
        grouped = defaultdict(set)
        for ent in self.ner(text):
            if ent["score"] >= 0.80 and len(ent["word"]) > 1 and not ent["word"].startswith("##"):
                grouped[ent["entity_group"]].add(ent["word"])
        names = {"PER": "Person", "ORG": "Organization", "LOC": "Location", "MISC": "Miscellaneous"}
        return {names.get(k, k): sorted(v) for k, v in grouped.items()}

    def summarize(self, text):
        if len(text.split()) < 60:          # too short for abstractive summarization
            return lead_k(text, 2) or text
        return self.summarizer(text)[0]

    def related(self, text, k=5):
        df, emb = self.corpus
        q = self.encoder.encode([text], normalize_embeddings=True)[0]
        sims = emb @ q
        idx = np.argsort(-sims)[:k]
        return [{"score": round(float(sims[i]), 3), "topic": C.AG_LABELS[int(df["label"].iloc[i])],
                 "text": df["text"].iloc[i][:220]} for i in idx]

    def answer(self, text, question):
        out = self.qa(question, text)
        return {"answer": out["answer"], "confidence": round(float(out["score"]), 3)}

    # ---------------------------------------------------------------- all
    @torch.no_grad()
    def analyze(self, raw_text, question=None):
        text = clean_text(raw_text)
        brief = {"topic_scores": self.classify(text), "entities": self.entities(text),
                 "summary": self.summarize(text), "related": self.related(text)}
        brief["topic"] = next(iter(brief["topic_scores"]))
        if question:
            brief["qa"] = self.answer(text, question)
        return brief


if __name__ == "__main__":
    import json
    sample = ("Apple Inc. reported record quarterly revenue on Thursday, driven by strong iPhone sales in "
              "China and India. The chief executive told analysts in Cupertino that the company's "
              "services business, including the App Store and Apple Music, grew 14 percent year over year. "
              "Shares rose 3 percent in after-hours trading on the Nasdaq. Analysts at Morgan Stanley said "
              "the results eased concerns about slowing demand for smartphones, although supply-chain "
              "costs and regulatory pressure from the European Union remain risks for the coming year.")
    print(json.dumps(NewsLens().analyze(sample, "How much did the services business grow?"), indent=2))
