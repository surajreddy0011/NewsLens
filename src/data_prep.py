"""
data_prep.py  (Owner: Suraj Sirikonda)
--------------------------------------
Downloads the AG News corpus, cleans it, removes duplicates, computes corpus
statistics and writes train / validation / test splits to data/processed/.

Cleaning steps (each one is explained in the report, Section 5.2):
  1. Unescape HTML entities (e.g. "&amp;", "#39;") that AG News inherited
     from its RSS-feed source.
  2. Strip HTML tags, URLs and stray back-slashes.
  3. Normalise whitespace and unicode quotes.
  4. Drop empty / very short articles (< 5 words).
  5. Drop exact duplicates (same cleaned text) so test articles cannot leak
     into training.
"""
import html
import json
import re

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

import config as C

TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
ENTITY_RE = re.compile(r"#\d+;")           # broken entities such as "#39;"
WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Apply the cleaning pipeline described in the module docstring."""
    text = html.unescape(text)
    text = ENTITY_RE.sub(lambda m: html.unescape("&" + m.group(0)), text)
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.replace("\\", " ")
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return WS_RE.sub(" ", text).strip()


def count_sentences(text: str) -> int:
    """Rough sentence count used only for corpus statistics."""
    return max(1, len(re.findall(r"[.!?]+(\s|$)", text)))


def main() -> None:
    C.set_seed()
    print("Downloading AG News ...")
    ds = load_dataset(C.AG_NEWS_ID)
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    raw_stats = {"raw_train": len(train_df), "raw_test": len(test_df)}

    for df in (train_df, test_df):
        df["text"] = df["text"].astype(str).map(clean_text)
        df["n_words"] = df["text"].str.split().str.len()

    # --- filtering ---------------------------------------------------------
    train_df = train_df[train_df["n_words"] >= 5]
    test_df = test_df[test_df["n_words"] >= 5]
    before = len(train_df)
    train_df = train_df.drop_duplicates(subset="text")
    dup_removed = before - len(train_df)
    # remove any training article that also appears in the test set (leakage)
    leak = train_df["text"].isin(set(test_df["text"]))
    train_df = train_df[~leak]

    # --- stratified validation split ---------------------------------------
    train_df, val_df = train_test_split(
        train_df, test_size=C.CLS_VAL_SIZE, stratify=train_df["label"], random_state=C.SEED
    )

    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        df[["text", "label"]].reset_index(drop=True).to_parquet(C.PROC_DIR / f"agnews_{name}.parquet")

    all_df = pd.concat([train_df, val_df, test_df])
    stats = {
        **raw_stats,
        "duplicates_removed": int(dup_removed),
        "train_test_leakage_removed": int(leak.sum()),
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "total_articles": len(all_df),
        "total_sentences": int(all_df["text"].map(count_sentences).sum()),
        "total_tokens": int(all_df["n_words"].sum()),
        "mean_words_per_article": round(float(all_df["n_words"].mean()), 2),
        "max_words_per_article": int(all_df["n_words"].max()),
        "label_distribution_train": {
            C.AG_LABELS[k]: int(v) for k, v in train_df["label"].value_counts().sort_index().items()
        },
    }
    with open(C.RESULTS_DIR / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
