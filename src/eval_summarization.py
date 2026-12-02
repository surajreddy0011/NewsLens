"""
eval_summarization.py  (Owner: Madhu Karishma)
----------------------------------------------
Compares four summarizers on CNN/DailyMail (v3.0.0) test articles against the
human-written highlights, using ROUGE-1, ROUGE-2 and ROUGE-L F-measures
(with Porter stemming) plus average summary length and latency.
"""
import json
import time

import numpy as np
from datasets import load_dataset
from rouge_score import rouge_scorer

import config as C
from summarizers import AbstractiveSummarizer, lead_k, textrank


def main():
    C.set_seed()
    device = C.get_device()
    ds = load_dataset(C.CNN_DM_ID, C.CNN_DM_CONFIG, split="test",
                      data_files={"test": "3.0.0/test-*.parquet"})
    ds = ds.shuffle(seed=C.SEED).select(range(C.SUM_EVAL_N))
    articles, refs = ds["article"], ds["highlights"]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    systems = {"Lead-3": lambda batch: [lead_k(a) for a in batch],
               "TextRank": lambda batch: [textrank(a) for a in batch]}
    for name, mid in C.SUM_MODELS.items():
        systems[name] = AbstractiveSummarizer(mid, device)

    results, examples = [], {}
    for name, fn in systems.items():
        preds, t0 = [], time.time()
        for i in range(0, len(articles), 8):
            preds.extend(fn(articles[i:i + 8]))
            print(f"{name}: {len(preds)}/{len(articles)}", flush=True)
        elapsed = time.time() - t0
        sc = [scorer.score(r, p) for r, p in zip(refs, preds)]
        res = {"model": name,
               **{k: round(float(np.mean([s[k].fmeasure for s in sc])) * 100, 2)
                  for k in ("rouge1", "rouge2", "rougeL")},
               "avg_words": round(float(np.mean([len(p.split()) for p in preds])), 1),
               "ms_per_article": round(elapsed / len(articles) * 1000, 1),
               "n_articles": len(articles)}
        print(json.dumps(res), flush=True)
        results.append(res)
        examples[name] = preds[:3]
    examples["reference"] = refs[:3]
    examples["article_start"] = [a[:600] for a in articles[:3]]
    with open(C.RESULTS_DIR / "summarization_results.json", "w") as fh:
        json.dump({"results": results, "examples": examples}, fh, indent=2)


if __name__ == "__main__":
    main()
