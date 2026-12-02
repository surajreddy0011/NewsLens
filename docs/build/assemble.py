"""
assemble.py - collects everything the report / deck builders need into results/summary.json.
Every number that appears in the report or the slides is read from this file, which in turn is
built only from (a) the metric files in results/, (b) the run configuration in src/config.py and
the saved model configs, and (c) the machine the experiments ran on.

Run from the project root:  .venv/bin/python docs/build/assemble.py [--demo]
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import config as C  # noqa: E402

S = json.loads((C.RESULTS_DIR / "summary.json").read_text())
bert = json.loads((C.RESULTS_DIR / "cls_distilbert_(20k,_1_epoch).json").read_text())
ckpt_cfg = json.loads((C.MODEL_DIR / "distilbert-agnews" / "config.json").read_text())


def ver(mod):
    return __import__(mod).__version__


def sysctl(key):
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return ""


# ---- software / hardware ----------------------------------------------------------
S["env"] = {"python": platform.python_version(), "torch": ver("torch"), "transformers": ver("transformers"),
            "datasets": ver("datasets"), "sklearn": ver("sklearn"), "gradio": ver("gradio"),
            "sentence_transformers": ver("sentence_transformers"), "macos": platform.mac_ver()[0],
            "cpu": sysctl("machdep.cpu.brand_string"), "cores": int(sysctl("hw.ncpu") or 0),
            "perf_cores": int(sysctl("hw.perflevel0.physicalcpu") or 0),
            "eff_cores": int(sysctl("hw.perflevel1.physicalcpu") or 0),
            "ram_gb": round(int(sysctl("hw.memsize") or 0) / 2**30), "torch_threads": torch.get_num_threads()}

# ---- run configuration ------------------------------------------------------------
batches_per_epoch = (C.CLS_TRAIN_SUBSET + C.BERT_BATCH - 1) // C.BERT_BATCH
planned_steps = C.BERT_EPOCHS * batches_per_epoch
# share of the 20k fine-tuning articles that fit in MAX_LEN WordPiece tokens
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.MODEL_DIR / "distilbert-agnews")
sub = pd.read_parquet(C.PROC_DIR / "agnews_train.parquet").sample(n=C.CLS_TRAIN_SUBSET, random_state=C.SEED)
lens = np.array([len(x) for x in tok(sub["text"].tolist())["input_ids"]])
emb = np.load(C.MODEL_DIR / "agnews_test_minilm.npy", mmap_mode="r")

S["cfg"] = {
    "seed": C.SEED, "subset": C.CLS_TRAIN_SUBSET, "max_len": C.MAX_LEN, "val_size": C.CLS_VAL_SIZE,
    "bert_epochs_trained": bert["epochs_trained"], "bert_epochs_planned": C.BERT_EPOCHS,
    "bert_steps": bert["train_steps"], "bert_steps_planned": planned_steps, "warmup_steps": int(0.1 * planned_steps),
    "bert_batch": C.BERT_BATCH, "bert_lr": C.BERT_LR, "weight_decay": 0.01, "grad_clip": 1.0, "bucket_mega": 50,
    "bert_val": [bert["val_acc_epoch1"]], "loss_first": bert["loss_curve"][0], "loss_last": bert["loss_curve"][-1],
    "eval_device": bert["eval_device"],
    "len_coverage_pct": round(float((lens <= C.MAX_LEN).mean() * 100), 2), "mean_wordpieces": round(float(lens.mean()), 1),
    "tfidf": {"ngram": "1-2", "min_df": 2, "max_features": 200000, "C": 4.0, "max_iter": 1000},
    "distilbert_arch": {"layers": ckpt_cfg.get("n_layers"), "dim": ckpt_cfg.get("dim"), "heads": ckpt_cfg.get("n_heads"),
                        "hidden_dim": ckpt_cfg.get("hidden_dim"), "vocab": ckpt_cfg.get("vocab_size"),
                        "dropout": ckpt_cfg.get("dropout"), "cls_dropout": ckpt_cfg.get("seq_classif_dropout")},
    "pipeline": {"ner_threshold": 0.80, "min_words_abstractive": 60, "gen_min": 20, "gen_max": 90, "beams": 4,
                 "no_repeat_ngram": 3, "sum_max_input": 512, "qa_window": 384, "qa_stride": 128, "qa_nbest": 20,
                 "qa_max_answer": 30, "related_k": 5, "min_article_words": 5, "emb_dim": int(emb.shape[1]),
                 "index_size": int(emb.shape[0])},
    "sum_eval_n": C.SUM_EVAL_N, "ner_eval_n": C.NER_EVAL_N, "qa_eval_n": C.QA_EVAL_N,
}
(C.RESULTS_DIR / "run_config.json").write_text(json.dumps(S["cfg"], indent=2))

S["figsize"] = {p.stem: list(Image.open(p).size) for p in C.FIG_DIR.glob("*.png")}
S["errors"] = json.loads((C.RESULTS_DIR / "distilbert_errors.json").read_text())[:6]
S["sum_examples"] = json.loads((C.RESULTS_DIR / "summarization_results.json").read_text())["examples"]

S["team"] = [
    {"name": "Suraj Sirikonda",
     "work": "Team lead; problem definition, data acquisition and cleaning, system architecture and diagrams, pipeline integration, Gradio demo",
     "sections": "Abstract, 1, 2, 3, 5.1-5.2"},
    {"name": "Badrinath Nooka",
     "work": "TF-IDF + LR baseline, DistilBERT fine-tuning (length-bucketed training) and test evaluation, classification error analysis",
     "sections": "4.2, 5.3, 5.7, 6.1"},
    {"name": "Preetham",
     "work": "Extractive QA reader and SQuAD evaluation, semantic retrieval (TF-IDF vs MiniLM), result figures, discussion",
     "sections": "4.1, 5.6, 6.4-6.6, 7, 8"},
    {"name": "Madhu Karishma",
     "work": "NER evaluation on CoNLL-2003; Lead-3, TextRank, T5-small and DistilBART summarization with ROUGE evaluation",
     "sections": "5.4-5.5, 6.2-6.3"},
]

# ---- abstract, keywords and narrative strings (numbers filled from the results) ----
c = S["classification"]; dB = c["DistilBERT (20k, 1 epoch)"]; tB = c["TF-IDF+LR (20k)"]
nb = S["ner"][0]; sm = {r["model"]: r for r in S["summarization"]}; q2 = S["qa"][1]; rt, re_ = S["retrieval"]
bart, lead = sm["DistilBART-CNN-6-6"], sm["Lead-3"]
S["abstract"] = (
    "Readers, analysts and media-monitoring teams face far more news than they can read, and existing tools "
    "either rely on brittle keyword rules or on expensive generative models that can hallucinate facts. This "
    "project presents NewsLens, a modular, multi-task Natural Language Processing pipeline that converts any "
    "English news article into a structured brief containing its topic, named entities, an abstractive summary, "
    "semantically related stories and extractive answers to user questions. We cleaned and de-duplicated "
    f"{S['data']['total_articles']:,} AG News articles ({S['data']['total_sentences']:,} sentences) and fine-tuned a "
    f"DistilBERT transformer for topic classification for one epoch on {C.CLS_TRAIN_SUBSET:,} articles, comparing it "
    f"with a TF-IDF + logistic-regression baseline trained on the same {C.CLS_TRAIN_SUBSET:,} articles. The other "
    "stages use pre-trained transformer models without further training, each compared with an alternative on a "
    "public benchmark: CoNLL-2003 for named entity recognition, CNN/DailyMail for summarization, SQuAD v1.1 for "
    "question answering and the AG News test set for retrieval. The fine-tuned DistilBERT reached "
    f"{dB['accuracy']*100:.2f}% accuracy, {dB['precision_macro']*100:.2f}% macro-precision, {dB['recall_macro']*100:.2f}% "
    f"macro-recall and {dB['f1_macro']*100:.2f}% macro-F1 on the {bert['test_articles']:,}-article test set, "
    f"{100*(dB['accuracy']-tB['accuracy']):.2f} accuracy points above TF-IDF + LR ({tB['accuracy']*100:.2f}%). "
    f"BERT-base-NER achieved {nb['f1']*100:.2f}% entity F1, DistilBART-CNN obtained the best ROUGE-1 "
    f"({bart['rouge1']:.2f} versus {lead['rouge1']:.2f} for Lead-3), TinyRoBERTa reached {q2['f1']:.2f} F1 on SQuAD, "
    f"and MiniLM embeddings improved retrieval Precision@5 from {rt['P@5']*100:.2f}% to {re_['P@5']*100:.2f}% over "
    "TF-IDF. The complete system runs on a laptop CPU and is demonstrated through an interactive web application.")
S["keywords"] = ("Natural language processing, transformers, DistilBERT, fine-tuning, text classification, named entity "
                 "recognition, abstractive summarization, question answering, semantic search, news analytics")
S["sum_takeaway"] = (f"DistilBART beats Lead-3 by {bart['rouge1']-lead['rouge1']:.2f} ROUGE-1 points with shorter summaries "
                     f"({bart['avg_words']} vs {lead['avg_words']} words). Lead-3 stays strong because news puts the key facts first.")
S["sum_notes"] = (f"For summarization we compared two extractive baselines, Lead-3 and TextRank, with two pre-trained abstractive "
                  f"transformers used as-is, T5-small and DistilBART, using ROUGE-1, ROUGE-2 and ROUGE-L on {lead['n_articles']} "
                  f"CNN/DailyMail test articles. DistilBART is best on all three metrics, with ROUGE-1 of {bart['rouge1']:.2f}, "
                  f"but Lead-3 is close at {lead['rouge1']:.2f}, because journalists put the most important facts first. "
                  "One caution: ROUGE does not measure factual accuracy. T5-small, for example, merged two facts into a "
                  "statement the article does not make, which is why NewsLens keeps entities and answers extractive.")

# ---- real demo output from the integrated pipeline -------------------------------
if "--demo" in sys.argv or "demo" not in S:
    from app import EXAMPLE  # noqa: E402  (same article as the Gradio demo)
    from pipeline import NewsLens  # noqa: E402
    q = "Which rocket will launch the satellite?"
    brief = NewsLens().analyze(EXAMPLE, q)
    S["demo"] = {"article": EXAMPLE, "question": q, "brief": brief}

(C.RESULTS_DIR / "summary.json").write_text(json.dumps(S, indent=2))
print(json.dumps({k: S[k] for k in ("env", "cfg")}, indent=2)[:3000])
print(json.dumps(S["demo"]["brief"], indent=2)[:2500])
