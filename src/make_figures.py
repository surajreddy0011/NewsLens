"""
make_figures.py  (Owner: Preetham)
----------------------------------
Reads every results/*.json file and produces the figures and the summary table
used in the report and the presentation (results/figures/*.png,
results/summary.json).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

import config as C  # noqa: E402

INK, MUTED = "#1F2A37", "#6B7280"
PALETTE = ["#9CA3AF", "#60A5FA", "#0E7490", "#F59E0B"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 200})


def load(name):
    with open(C.RESULTS_DIR / name) as fh:
        return json.load(fh)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def classification_figs():
    """Only the two classifiers reported: TF-IDF+LR (20k) and DistilBERT (20k, 1 epoch)."""
    names = ["TF-IDF+LR (20k)", "DistilBERT (20k, 1 epoch)"]
    files = ["cls_tf-idflr_(20k).json", "cls_distilbert_(20k,_1_epoch).json"]
    res = {n: load(f) for n, f in zip(names, files)}
    short = ["TF-IDF + LR", "DistilBERT (1 epoch)"]
    colors = [PALETTE[0], PALETTE[2]]

    # grouped bar: accuracy / macro-P / macro-R / macro-F1
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "Macro-F1"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.36
    for i, n in enumerate(names):
        vals = [res[n][m] * 100 for m in metrics]
        bars = ax.bar(np.arange(4) + (i - 0.5) * w, vals, w, label=short[i], color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(88, 93)
    ax.set_xticks(np.arange(4), labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("AG News test set (7,600 articles); both models trained on the same 20,000 articles",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    savefig(fig, "cls_comparison.png")

    # confusion matrix for DistilBERT
    cm = np.array(res[names[1]]["confusion_matrix"])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=C.AG_LABELS, yticklabels=C.AG_LABELS, annot_kws={"fontsize": 10})
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("DistilBERT (1 epoch) confusion matrix", fontsize=11, color=INK, loc="left")
    savefig(fig, "cls_confusion_distilbert.png")

    # per-class F1
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, n in enumerate(names):
        vals = [res[n]["f1_per_class"][l] * 100 for l in C.AG_LABELS]
        bars = ax.bar(np.arange(4) + (i - 0.5) * w, vals, w, label=short[i], color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(4), C.AG_LABELS)
    ax.set_ylim(80, 100); ax.set_ylabel("F1 (%)")
    ax.set_title("Per-class F1 score on the AG News test set", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper left")
    savefig(fig, "cls_per_class_f1.png")

    # DistilBERT epoch-1 loss curve (parsed from results/log_distilbert.txt)
    lc = res[names[1]]["loss_curve"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot([p["step"] for p in lc], [p["loss"] for p in lc], color=PALETTE[2], lw=2, marker="o", ms=3)
    ax.set_xlabel("Training step (epoch 1)"); ax.set_ylabel("Cross-entropy loss")
    ax.set_title("DistilBERT fine-tuning loss (mean of every 50 steps)", fontsize=11, color=INK, loc="left")
    savefig(fig, "distilbert_loss.png")
    return res


def other_figs():
    out = {}
    s = load("summarization_results.json")["results"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.2
    keys, labels = ["rouge1", "rouge2", "rougeL"], ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    for i, r in enumerate(s):
        vals = [r[k] for k in keys]
        bars = ax.bar(np.arange(3) + (i - 1.5) * w, vals, w, label=r["model"], color=PALETTE[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(3), labels); ax.set_ylabel("F-measure (%)")
    ax.set_title(f"Summarization: {s[0]['n_articles']} CNN/DailyMail 3.0.0 test articles", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper right")
    ax.set_ylim(0, max(r["rouge1"] for r in s) + 8)
    savefig(fig, "summarization_rouge.png")
    out["summarization"] = s

    ner = load("ner_results.json")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    types = ["PER", "ORG", "LOC", "MISC"]
    w = 0.35
    for i, r in enumerate(ner):
        vals = [r["per_type_f1"][t] * 100 for t in types] + [r["f1"] * 100]
        bars = ax.bar(np.arange(5) + (i - 0.5) * w, vals, w, label=r["model"], color=PALETTE[i + 1])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(5), types + ["Overall"]); ax.set_ylim(60, 102); ax.set_ylabel("Entity F1 (%)")
    ax.set_title(f"NER: {ner[0]['sentences']:,} CoNLL-2003 test sentences (entity-level F1, seqeval)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    savefig(fig, "ner_f1.png")
    out["ner"] = ner

    qr = load("qa_retrieval_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    w = 0.36
    for i, (k, lab) in enumerate((("exact_match", "Exact Match"), ("f1", "F1"))):
        vals = [r[k] for r in qr["qa"]]
        bars = ax.bar(np.arange(len(vals)) + (i - 0.5) * w, vals, w, label=lab, color=[PALETTE[2], PALETTE[1]][i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(len(qr["qa"])), [r["model"] for r in qr["qa"]])
    ax.set_ylim(60, 100); ax.set_ylabel("Score (%)")
    ax.set_title(f"QA: {qr['qa'][0]['n_questions']:,} SQuAD v1.1 validation questions", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1]
    for i, r in enumerate(qr["retrieval"]):
        vals = [r["P@5"] * 100, r["P@10"] * 100, r["MRR"] * 100]
        bars = ax.bar(np.arange(3) + (i - 0.5) * w, vals, w, label=r["model"], color=[PALETTE[0], PALETTE[2]][i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(3), ["Precision@5", "Precision@10", "MRR"])
    ax.set_ylim(60, 100); ax.set_ylabel("Score (%)")
    ax.set_title("Retrieval: 7,600 AG News test queries", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    savefig(fig, "qa_retrieval.png")
    out.update(qr)
    return out


def main():
    cls = classification_figs()
    other = other_figs()
    summary = {"classification": {k: {m: v[m] for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                                                         "inference_ms_per_article", "parameters", "train_size",
                                                         "f1_per_class", "confusion_matrix")}
                                  for k, v in cls.items()},
               **other, "data": load("data_stats.json")}
    with open(C.RESULTS_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
