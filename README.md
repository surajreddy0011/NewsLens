# NewsLens: A Multi-Task Transformer Pipeline for News Understanding

**University of Central Missouri · Course: NLP · Instructor: Tsai**

Code: https://github.com/surajreddy0011/NewsLens

## Team

| Member | Role and responsibilities |
|---|---|
| **Suraj Sirikonda** (team lead) | Problem definition, data acquisition and cleaning (`src/data_prep.py`), system architecture, pipeline integration (`src/pipeline.py`), Gradio demo (`app.py`) |
| **Badrinath Nooka** | Topic classification: TF-IDF + Logistic Regression baseline (`src/train_baselines.py`), DistilBERT fine-tuning and evaluation (`src/train_transformer.py`, `src/eval_distilbert.py`), error analysis |
| **Preetham** | Extractive question answering and semantic retrieval (`src/eval_qa_retrieval.py`), result visualisation (`src/make_figures.py`), evaluation write-up |
| **Madhu Karishma** | Named Entity Recognition evaluation (`src/eval_ner.py`), extractive and abstractive summarization (`src/summarizers.py`, `src/eval_summarization.py`) |

## Introduction

People read news faster than they can process it. A single breaking story is usually reported across hundreds of articles, each full of people, organisations and places. **NewsLens** turns any raw news article into a structured *news brief* in one pass. The brief contains:

1. **Topic**: World, Sports, Business or Sci/Tech, predicted by a **DistilBERT model we fine-tuned** on AG News.
2. **Named entities**: people, organisations, locations and miscellaneous names, found by a BERT token-classification model.
3. **Summary**: a short abstractive summary written by DistilBART-CNN, with Lead-k as an extractive fallback.
4. **Related stories**: semantic search over a news index using Sentence-BERT (MiniLM) embeddings.
5. **Question answering**: the user asks a free-form question and an extractive TinyRoBERTa-SQuAD2 reader (chosen over DistilBERT-SQuAD after evaluation) finds the answer span.

Every stage is evaluated against a classical or alternative baseline using at least three metrics. The table below lists the comparisons.

| Task | Dataset | Models compared | Metrics |
|---|---|---|---|
| Topic classification | AG News (127,491 articles, 189,655 sentences, 4,832,602 tokens) | TF-IDF+LR vs **fine-tuned DistilBERT** (same 20k training articles) | Accuracy, Precision, Recall, Macro-F1 |
| NER | CoNLL-2003 test | BERT-base-NER vs DistilBERT-NER | Entity Precision / Recall / F1 |
| Summarization | CNN/DailyMail 3.0.0 test | Lead-3 vs TextRank vs T5-small vs DistilBART-CNN | ROUGE-1 / 2 / L |
| Question answering | SQuAD v1.1 validation | DistilBERT-SQuAD vs TinyRoBERTa-SQuAD2 | Exact Match, F1, latency |
| Related-story retrieval | AG News test (7.6k) | TF-IDF cosine vs MiniLM embeddings | P@5, P@10, MRR |

## Repository layout

```
app.py                      Gradio demo (the live demo for the presentation)
src/config.py               paths, model ids, hyper-parameters, device selection
src/data_prep.py            download + clean + split AG News, corpus statistics
src/train_baselines.py      TF-IDF+LR classifier (BiLSTM code included, not evaluated: future work)
src/train_transformer.py    DistilBERT fine-tuning (length-bucketed, AdamW + warm-up)
src/eval_distilbert.py      test-set evaluation of the saved epoch-1 DistilBERT checkpoint
src/eval_ner.py             NER evaluation with seqeval
src/summarizers.py          Lead-k, TextRank, abstractive seq2seq wrapper
src/qa_reader.py            extractive QA reader (sliding windows + best-span search)
src/eval_summarization.py   ROUGE evaluation
src/eval_qa_retrieval.py    SQuAD EM/F1 and retrieval P@k/MRR
src/pipeline.py             NewsLens orchestrator used by the demo
src/make_diagrams.py        architecture and workflow diagrams
src/make_figures.py         figures + results/summary.json
results/                    metrics (JSON), logs and figures
docs/                       final report (.docx) and presentation (.pptx)
```

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python data_prep.py             # ~1 min, downloads AG News
python train_transformer.py     # fine-tunes DistilBERT (we used the epoch-1 checkpoint)
python eval_distilbert.py       # evaluates models/distilbert-agnews on the test set
python train_baselines.py       # TF-IDF+LR (20k) results used in the report
python eval_ner.py
python eval_summarization.py
python eval_qa_retrieval.py
python make_figures.py
cd .. && python app.py          # open http://127.0.0.1:7860
```

All scripts select the device automatically: CUDA, then Apple MPS on macOS 15 or later, then CPU. Set `NEWSLENS_DEVICE=cpu` to force the CPU. Random seeds are fixed at 42.

## Datasets and models (all public)

- Datasets: AG News (topic classification and retrieval), CoNLL-2003 (NER), CNN/DailyMail 3.0.0 (summarization) and SQuAD v1.1 (question answering). All are downloaded from the Hugging Face Hub.
- Model **fine-tuned by the team**: DistilBERT (uncased), fine-tuned on 20,000 AG News articles for 1 epoch.
- Model **trained by the team from scratch**: TF-IDF + Logistic Regression, trained on the same 20,000 articles.
- **Pre-trained models used as-is**, with no further training: BERT-base-NER, DistilBERT-NER, T5-small, DistilBART-CNN-6-6, DistilBERT-SQuAD, TinyRoBERTa-SQuAD2 and all-MiniLM-L6-v2.
- The exact Hub identifiers for every dataset and model are in `src/config.py`.

## Status and future work

- `src/train_baselines.py` also contains a BiLSTM baseline. It has **not** been evaluated for this report and is listed as future work.
- DistilBERT was fine-tuned for **1 epoch**; the planned second epoch was not completed. `src/eval_distilbert.py` evaluates the saved epoch-1 checkpoint.
- The PyTorch Apple-GPU (MPS) backend crashes on macOS 14, so all training and evaluation ran on the CPU.
