"""
eval_ner.py  (Owner: Madhu Karishma)
------------------------------------
Evaluates two transformer NER models on the CoNLL-2003 English test set
(Reuters newswire, PER / ORG / LOC / MISC entities):

    * dslim/bert-base-NER   (BERT-base, 110M params, fine-tuned on CoNLL-2003)
    * dslim/distilbert-NER  (DistilBERT, 66M params, fine-tuned on CoNLL-2003)

Words are fed pre-split; the label of the FIRST word-piece of each word is used
as that word's prediction (standard practice). Entity-level Precision, Recall
and F1 are computed with seqeval (exact span + type match).
"""
import json
import time

import torch
from datasets import load_dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import AutoModelForTokenClassification, AutoTokenizer

import config as C

CONLL_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]


def load_conll():
    # The Hub's auto-converted parquet branch avoids running a dataset script.
    ds = load_dataset(C.CONLL_ID, split="test", revision="refs/convert/parquet")
    ds = ds.filter(lambda ex: len(ex["tokens"]) > 0 and ex["tokens"][0] != "-DOCSTART-")
    return ds.select(range(min(C.NER_EVAL_N, len(ds))))


@torch.no_grad()
def predict_words(model, tok, words_batch, device):
    enc = tok(words_batch, is_split_into_words=True, truncation=True, padding=True,
              max_length=256, return_tensors="pt")
    logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu()
    out = []
    for b, words in enumerate(words_batch):
        word_ids = enc.word_ids(b)
        labels, seen = ["O"] * len(words), set()
        for pos, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            labels[wid] = model.config.id2label[int(logits[b, pos])]
        out.append(labels)
    return out


def main():
    device = C.get_device()
    ds = load_conll()
    gold = [[CONLL_TAGS[t] for t in ex["ner_tags"]] for ex in ds]
    words = [ex["tokens"] for ex in ds]
    n_tokens = sum(len(w) for w in words)
    results = []
    for name, mid in C.NER_MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForTokenClassification.from_pretrained(mid).to(device).eval()
        preds, t0 = [], time.time()
        for i in range(0, len(words), 32):
            preds.extend(predict_words(model, tok, words[i:i + 32], device))
        elapsed = time.time() - t0
        rep = classification_report(gold, preds, output_dict=True)
        res = {
            "model": name, "hf_id": mid,
            "precision": round(precision_score(gold, preds), 4),
            "recall": round(recall_score(gold, preds), 4),
            "f1": round(f1_score(gold, preds), 4),
            "per_type_f1": {k: round(v["f1-score"], 4) for k, v in rep.items() if k in ("PER", "ORG", "LOC", "MISC")},
            "sentences": len(words), "tokens": n_tokens,
            "ms_per_sentence": round(elapsed / len(words) * 1000, 2),
            "parameters": int(sum(p.numel() for p in model.parameters())),
        }
        print(json.dumps(res, indent=2))
        results.append(res)
        del model
    with open(C.RESULTS_DIR / "ner_results.json", "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
