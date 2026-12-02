"""
make_diagrams.py  (Owner: Suraj Sirikonda)
------------------------------------------
Draws the system-architecture and training-workflow diagrams used in the
report and slides (results/figures/architecture.png, workflow.png).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import config as C  # noqa: E402

INK = "#1F2A37"
TEAL, TEAL_L = "#0E7490", "#CFFAFE"
AMBER, AMBER_L = "#B45309", "#FEF3C7"
GRAY, GRAY_L = "#4B5563", "#F3F4F6"


def box(ax, x, y, w, h, title, sub="", fc=GRAY_L, ec=GRAY, tsize=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center",
            fontsize=tsize, weight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8.3, color=GRAY)


def arrow(ax, x1, y1, x2, y2, color=GRAY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.4, color=color, shrinkA=2, shrinkB=2))


def architecture():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12); ax.set_ylim(0.3, 6.9); ax.axis("off")

    # input + preprocessing
    box(ax, 0.2, 2.85, 1.7, 0.9, "Raw article", "user text / news feed")
    box(ax, 2.3, 2.85, 1.8, 0.9, "Preprocessing", "unescape, strip HTML,\nnormalise whitespace")
    arrow(ax, 1.9, 3.3, 2.3, 3.3)

    # five task heads (amber = trained by the team, teal = pre-trained & adapted)
    heads = [
        ("Topic classifier", "DistilBERT fine-tuned on AG News", AMBER_L, AMBER),
        ("Named entities", "BERT-base-NER (CoNLL-2003)", TEAL_L, TEAL),
        ("Summarizer", "DistilBART-CNN / Lead-3 fallback", TEAL_L, TEAL),
        ("Related stories", "MiniLM embeddings + cosine kNN", TEAL_L, TEAL),
        ("Question answering", "TinyRoBERTa-SQuAD2 span extraction", TEAL_L, TEAL),
    ]
    ys = [5.25, 4.15, 3.05, 1.95, 0.85]
    for (t, sub, fc, ec), y in zip(heads, ys):
        box(ax, 5.0, y, 3.1, 0.85, t, sub, fc, ec)
        arrow(ax, 4.1, 3.3, 5.0, y + 0.42)
        arrow(ax, 8.1, y + 0.42, 10.2, y + 0.42)

    # side inputs
    ax.text(4.3, 0.55, "user question", fontsize=8.3, color=GRAY, ha="center", style="italic")
    arrow(ax, 4.45, 0.7, 5.0, 1.05)
    ax.add_patch(FancyBboxPatch((8.45, 1.5), 1.35, 0.62, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=GRAY_L, ec=GRAY, lw=1.4))
    ax.text(9.125, 1.88, "News index", ha="center", va="center", fontsize=9, weight="bold", color=INK)
    ax.text(9.125, 1.65, "7.6k embeddings", ha="center", va="center", fontsize=7.8, color=GRAY)
    arrow(ax, 8.45, 1.81, 8.1, 2.05)

    # output: one tall "news brief" box collecting every head
    ax.add_patch(FancyBboxPatch((10.2, 0.85), 1.65, 5.25, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#E0E7FF", ec="#4338CA", lw=1.6))
    ax.text(11.025, 5.6, "News brief", ha="center", va="center", fontsize=11, weight="bold", color=INK)
    ax.text(11.025, 3.4, "topic +\nconfidence\n\nentities\n(PER/ORG/\nLOC/MISC)\n\nsummary\n\nrelated\nstories\n\nanswer span",
            ha="center", va="center", fontsize=8.6, color=GRAY, linespacing=1.15)

    ax.text(0.2, 6.65, "NewsLens system architecture", fontsize=14, weight="bold", color=INK)
    ax.text(0.2, 6.3, "Amber = model fine-tuned by the team;  teal = pre-trained transformer used as-is",
            fontsize=9, color=GRAY)
    fig.savefig(C.FIG_DIR / "architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(12, 2.9))
    ax.set_xlim(0, 12); ax.set_ylim(0, 2.9); ax.axis("off")
    steps = [("1. Acquire", "AG News, CNN/DM,\nCoNLL-03, SQuAD"),
             ("2. Clean", "HTML/entity fixes,\ndedup, leakage check"),
             ("3. Split", "train 114.9k / val 5k\n/ test 7.6k"),
             ("4. Train", "TF-IDF+LR (20k) and\nDistilBERT (1 epoch)"),
             ("5. Evaluate", "Acc, P, R, F1, ROUGE,\nEM, P@k, MRR"),
             ("6. Integrate", "NewsLens pipeline\n+ Gradio demo")]
    w, gap = 1.75, 0.27
    for i, (t, s) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        fc, ec = (AMBER_L, AMBER) if i == 3 else (TEAL_L, TEAL)
        box(ax, x, 0.5, w, 1.35, t, s, fc, ec)
        ax.texts[-1].set_position((x + w / 2, 0.92))
        ax.texts[-2].set_position((x + w / 2, 1.5))
        if i < len(steps) - 1:
            arrow(ax, x + w, 1.17, x + w + gap, 1.17)
    ax.text(0.1, 2.45, "End-to-end experimental workflow", fontsize=14, weight="bold", color=INK)
    fig.savefig(C.FIG_DIR / "workflow.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    workflow()
    print("saved diagrams to", C.FIG_DIR)
