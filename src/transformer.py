"""Fake news detection on FakeNewsNet headlines with a small Transformer.

Experiments:
    random   - stratified random split
    grouped  - split by news website (no website in both train and test)
    masked   - random split, 25% of words replaced by [MASK] during training
    cross    - train on one dataset, test on the other (gossipcop <-> politifact)

A TF-IDF + logistic regression baseline is trained on the same splits.

Usage:
    python src/transformer.py --experiments random grouped masked cross --seeds 42 43 44 --save-model models
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

EXPERIMENTS = ("random", "grouped", "masked", "cross")
EVAL_MASK_RATES = (0.0, 0.1, 0.25, 0.5)
DATASETS = ("politifact", "gossipcop")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text))


# ---------------------------------------------------------------- data

def fix_mojibake(text: str) -> str:
    # some titles were saved with the wrong encoding, e.g. "â€™" instead of "’"
    if "â" in text or "Ã" in text:
        try:
            return text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
    return text


def website_of(url, row_id: str) -> str:
    if not isinstance(url, str) or not url.strip():
        return f"unknown:{row_id}"  # no url -> own group
    host = re.sub(r"^[a-z]+://", "", url.strip().lower()).split("/")[0]
    return host.removeprefix("www.") or f"unknown:{row_id}"


def load_fakenewsnet(data_dir: Path) -> pd.DataFrame:
    """Load the 4 FakeNewsNet csv files into one cleaned dataframe (label 1 = fake)."""
    parts = []
    for dataset in DATASETS:
        for kind, label in (("fake", 1), ("real", 0)):
            path = Path(data_dir) / f"{dataset}_{kind}.csv"
            if not path.exists():
                raise SystemExit(f"Missing data file: {path}")
            part = pd.read_csv(path, dtype=str)
            part["label"], part["dataset"] = label, dataset
            parts.append(part)
    df = pd.concat(parts, ignore_index=True)

    df["text"] = df["title"].fillna("").map(fix_mojibake).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0]

    # drop duplicate titles; if the same title is both fake and real, drop it completely
    key = df["dataset"] + "|" + df["text"].str.lower()
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    df = df[~conflicting]
    df = df[~key[~conflicting].duplicated()]

    df["source"] = [website_of(u, i) for u, i in zip(df["news_url"], df["id"])]
    df["n_tweets"] = df["tweet_ids"].fillna("").map(lambda s: len(s.split()))
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    return df[["id", "text", "label", "dataset", "source", "n_tweets"]]


# ---------------------------------------------------------------- tokenizer

# words + some punctuation that is common in fake titles ("BREAKING:", "!", "?")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?:\"$%]")
PAD, UNK, MASK = 0, 1, 2
SPECIALS = ["[PAD]", "[UNK]", "[MASK]"]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class Vocab:
    def __init__(self, words: list[str]):
        self.itos = list(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts, min_freq: int = 2, max_size: int = 30000) -> "Vocab":
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls(SPECIALS + words)

    def encode(self, texts, max_len: int) -> np.ndarray:
        ids = np.full((len(texts), max_len), PAD, dtype=np.int64)
        for i, text in enumerate(texts):
            tokens = tokenize(text)[:max_len]
            ids[i, :len(tokens)] = [self.stoi.get(t, UNK) for t in tokens]
        return ids


@dataclass
class TextData:
    ids: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return self.ids.shape[0]

    def subset(self, idx) -> "TextData":
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.ids.device)
        return TextData(self.ids[idx], self.y[idx])


def trim(ids: torch.Tensor) -> torch.Tensor:
    # remove padding columns at the end of a batch (faster)
    longest = int((ids != PAD).sum(1).max().item()) if len(ids) else 1
    return ids[:, :max(longest, 1)]


def mask_words(ids: torch.Tensor, rate: float, generator=None) -> torch.Tensor:
    if rate <= 0:
        return ids
    hide = (torch.rand(ids.shape, generator=generator) < rate).to(ids.device) & (ids != PAD)
    return ids.masked_fill(hide, MASK)


# ---------------------------------------------------------------- model

class Block(nn.Module):
    """Pre-norm transformer block. Can keep its attention weights for explain.py."""

    def __init__(self, d: int, heads: int, dropout: float, ff_mult: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d * ff_mult, d))
        self.drop = nn.Dropout(dropout)
        self.store_attn = False
        self.last_attn: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, w = self.attn(h, h, h, key_padding_mask=pad_mask,
                         need_weights=self.store_attn, average_attn_weights=False)
        if self.store_attn:
            self.last_attn = w.detach()
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.ln2(x)))


class NewsTransformer(nn.Module):
    """Token + position embeddings, a [CLS] token, transformer blocks, linear head on [CLS]."""

    def __init__(self, vocab_size: int, max_len: int, n_out: int = 2, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1, ff_mult: int = 2):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, dropout, ff_mult) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.tok(ids)

    def forward_embeddings(self, emb: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # separate from forward() so integrated gradients can work on the embeddings
        b, length, _ = emb.shape
        x = torch.cat([self.cls.expand(b, -1, -1), emb], 1) + self.pos[:, :length + 1]
        x = self.emb_drop(x)
        cls_pad = torch.zeros(b, 1, dtype=torch.bool, device=pad_mask.device)
        pad_full = torch.cat([cls_pad, pad_mask], 1)
        for blk in self.blocks:
            x = blk(x, pad_full)
        return self.head(self.norm(x[:, 0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.forward_embeddings(self.embed(ids), ids == PAD)

    def set_store_attention(self, on: bool) -> None:
        for b in self.blocks:
            b.store_attn = on
            b.last_attn = None


def build_model(cfg: dict) -> NewsTransformer:
    return NewsTransformer(cfg["vocab_size"], cfg["max_len"], 2, cfg["d_model"],
                           cfg["n_heads"], cfg["n_layers"], cfg["dropout"], cfg["ff_mult"])


# ---------------------------------------------------------------- training / evaluation

@torch.no_grad()
def predict_proba(model: nn.Module, data: TextData, batch_size: int = 512,
                  mask_rate: float = 0.0, seed: int = 0) -> np.ndarray:
    """Returns P(fake) for every headline. mask_rate hides that share of words."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)  # same masked words for every model
    probs = []
    for start in range(0, len(data), batch_size):
        ids = trim(data.ids[start:start + batch_size])
        ids = mask_words(ids, mask_rate, gen)
        probs.append(model(ids).softmax(-1)[:, 1])
    return torch.cat(probs).cpu().numpy()


def compute_metrics(prob_fake: np.ndarray, y: np.ndarray) -> dict:
    # macro-F1 is the main metric because the classes are unbalanced
    pred = (prob_fake >= 0.5).astype(int)
    m = {"accuracy": accuracy_score(y, pred),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
         "fake_precision": precision_score(y, pred, pos_label=1, zero_division=0),
         "fake_recall": recall_score(y, pred, pos_label=1, zero_division=0)}
    try:
        m["roc_auc"] = roc_auc_score(y, prob_fake)
    except ValueError:  # only one class in y
        m["roc_auc"] = float("nan")
    return m


def class_weights(y: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(y, minlength=2).float().clamp(min=1)
    return (counts.sum() / (2 * counts)).to(y.device)


def train_model(model: nn.Module, train: TextData, val: TextData, args, mask_rate: float):
    """AdamW with early stopping on the weighted validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = class_weights(train.y)
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train))
        for start in range(0, len(train), args.batch_size):
            b = train.subset(order[start:start + args.batch_size].numpy())
            ids = mask_words(trim(b.ids), mask_rate)
            loss = F.cross_entropy(model(ids), b.y, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        p = torch.tensor(predict_proba(model, val), device=val.y.device).clamp(1e-6, 1 - 1e-6)
        val_loss = F.nll_loss(torch.stack([1 - p, p], 1).log(), val.y, weight=weights).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


# ---------------------------------------------------------------- splits

def random_split(idx: np.ndarray, held_out: float, seed: int, strata: np.ndarray):
    return train_test_split(idx, test_size=held_out, random_state=seed, stratify=strata[idx])


def website_split(idx: np.ndarray, held_out: float, seed: int, sources: np.ndarray):
    """Hold out whole websites until ~held_out of the rows are reached.
    Websites that would overshoot the target too much are skipped."""
    rng = np.random.default_rng(seed)
    sizes = pd.Series(sources[idx]).value_counts()
    sites = sizes.index.to_numpy().copy()
    rng.shuffle(sites)
    target, total, chosen = held_out * len(idx), 0, set()
    for site in sites:
        if total >= target:
            break
        if total + sizes[site] <= target * 1.1:
            chosen.add(site)
            total += sizes[site]
    is_held = np.isin(sources[idx], list(chosen))
    return idx[~is_held], idx[is_held]


def make_splits(df: pd.DataFrame, exp: str, args, seed: int):
    """Returns a list of (fold_name, train_idx, val_idx, test_idx)."""
    idx = np.arange(len(df))
    strata = (df["dataset"] + "_" + df["label"].astype(str)).to_numpy()
    val_share = args.val_size / (1 - args.test_size)

    if exp in ("random", "masked"):
        rest, test = random_split(idx, args.test_size, seed, strata)
        train, val = random_split(rest, val_share, seed, strata)
        return [("", train, val, test)]

    if exp == "grouped":
        sources = df["source"].to_numpy()
        rest, test = website_split(idx, args.test_size, seed, sources)
        train, val = website_split(rest, val_share, seed, sources)
        return [("", train, val, test)]

    if exp == "cross":
        folds = []
        for train_on, test_on in (("gossipcop", "politifact"), ("politifact", "gossipcop")):
            pool = idx[df["dataset"].to_numpy() == train_on]
            test = idx[df["dataset"].to_numpy() == test_on]
            train, val = random_split(pool, args.val_size, seed, strata)
            folds.append((f"{train_on}->{test_on}", train, val, test))
        return folds
    raise ValueError(f"Unknown experiment: {exp}")


# ---------------------------------------------------------------- baseline

def run_baseline(df: pd.DataFrame, train_rows, test_rows, seed: int) -> dict:
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectorizer.fit_transform(df["text"].iloc[train_rows])
    x_test = vectorizer.transform(df["text"].iloc[test_rows])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(x_train, df["label"].iloc[train_rows])
    return compute_metrics(clf.predict_proba(x_test)[:, 1], df["label"].iloc[test_rows].to_numpy())


# ---------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--save-model", type=Path, nargs="?", const=Path("models"), default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--mask-rate", type=float, default=0.25, help="word masking rate for 'masked'")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--quick", action="store_true", help="few epochs, for testing")
    p.add_argument("--max-len", type=int, default=40)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ff-mult", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.quick:
        args.epochs, args.patience = 4, 2
    return args


def describe_data(df: pd.DataFrame, out_dir: Path) -> None:
    table = (df.groupby("dataset")
               .agg(headlines=("label", "size"), fake=("label", "sum"),
                    websites=("source", "nunique"),
                    median_words=("text", lambda s: s.map(lambda t: len(tokenize(t))).median()),
                    median_tweets=("n_tweets", "median"))
               .reset_index())
    table["fake_share"] = (table["fake"] / table["headlines"]).round(3)
    table.to_csv(out_dir / "dataset_summary.csv", index=False)
    print("Dataset (after cleaning):")
    print(table.to_string(index=False), "\n")


def main():
    args = parse_args()
    device = get_device(args.device)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.save_model:
        args.save_model.mkdir(parents=True, exist_ok=True)

    df = load_fakenewsnet(args.data_dir)
    describe_data(df, args.results_dir)
    print(f"Device: {device}   Plan: {len(args.experiments)} experiments x {len(args.seeds)} seeds\n")
    labels = df["label"].to_numpy()

    rows = []
    for exp in args.experiments:
        for seed in args.seeds:
            for fold, train_rows, val_rows, test_rows in make_splits(df, exp, args, seed):
                set_seed(seed)
                start_time = time.time()
                info = {"experiment": exp, "seed": seed, "fold": fold, "n_train": len(train_rows),
                        "n_val": len(val_rows), "n_test": len(test_rows),
                        "test_fake_share": round(float(labels[test_rows].mean()), 3)}

                # vocab from training titles only
                vocab = Vocab.build(df["text"].iloc[train_rows], min_freq=args.min_freq)
                ids = torch.tensor(vocab.encode(df["text"].tolist(), args.max_len), device=device)
                data = TextData(ids, torch.tensor(labels, device=device))
                train, val, test = data.subset(train_rows), data.subset(val_rows), data.subset(test_rows)

                cfg = {"vocab_size": len(vocab), "max_len": args.max_len, "d_model": args.d_model,
                       "n_heads": args.n_heads, "n_layers": args.n_layers,
                       "dropout": args.dropout, "ff_mult": args.ff_mult}
                model = build_model(cfg).to(device)
                train_mask_rate = args.mask_rate if exp == "masked" else 0.0
                model, best_epoch = train_model(model, train, val, args, train_mask_rate)

                # evaluate on clean titles and with some words masked
                run_metrics = {}
                for rate in EVAL_MASK_RATES:
                    m = compute_metrics(predict_proba(model, test, mask_rate=rate, seed=seed),
                                        labels[test_rows])
                    run_metrics[str(rate)] = m
                    rows.append({"model": "transformer", **info, "eval_mask_rate": rate, **m,
                                 "best_epoch": best_epoch})

                baseline_f1 = ""
                if not args.no_baseline:
                    b = run_baseline(df, train_rows, test_rows, seed)
                    rows.append({"model": "tfidf_logreg", **info, "eval_mask_rate": 0.0, **b})
                    baseline_f1 = f"  | baseline macro_f1={b['macro_f1']:.3f}"

                c = run_metrics["0.0"]
                label = f"{exp} {fold}".strip()
                print(f"[{label:34s} seed={seed}] macro_f1={c['macro_f1']:.3f}  auc={c['roc_auc']:.3f}  "
                      f"fake P/R={c['fake_precision']:.2f}/{c['fake_recall']:.2f}{baseline_f1}  "
                      f"({time.time() - start_time:.0f}s)")

                if args.save_model:
                    name = safe_name("_".join(x for x in (exp, f"seed{seed}", fold.replace("->", "-to-")) if x))
                    torch.save({
                        "experiment": exp, "seed": seed, "fold": fold,
                        "model_config": cfg, "vocab": vocab.itos,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "data_dir": str(args.data_dir), "test_idx": [int(i) for i in test_rows],
                        "train_mask_rate": train_mask_rate, "metrics": run_metrics,
                    }, args.save_model / f"{name}.pt")

    report(pd.DataFrame(rows), args)


def report(runs: pd.DataFrame, args) -> None:
    runs["setting"] = (runs["experiment"] + " " + runs["fold"]).str.strip()
    runs.to_csv(args.results_dir / "transformer_runs.csv", index=False)
    metrics = ["macro_f1", "roc_auc", "accuracy", "fake_precision", "fake_recall"]
    summary = runs.groupby(["model", "setting", "eval_mask_rate"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(args.results_dir / "transformer_summary.csv", index=False)
    (args.results_dir / "transformer_config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))

    clean = summary[summary["eval_mask_rate"] == 0.0]
    settings = list(dict.fromkeys(runs["setting"]))
    print("\n=== Test scores (mean ± std over seeds) ===")
    print(f"  {'setting':32s} {'Transformer macro-F1':>21s} {'AUC':>7s}   {'Baseline macro-F1':>18s} {'AUC':>7s}")
    for s in settings:
        line = f"  {s:32s}"
        for model in ("transformer", "tfidf_logreg"):
            r = clean[(clean["model"] == model) & (clean["setting"] == s)]
            if len(r):
                r = r.iloc[0]
                line += f" {r.macro_f1_mean:>13.3f}±{r.macro_f1_std:.3f} {r.roc_auc_mean:>7.3f}  "
        print(line)

    t = summary[summary["model"] == "transformer"]
    print("\n=== Transformer macro-F1 with masked test words ===")
    print(t.pivot(index="setting", columns="eval_mask_rate", values="macro_f1_mean")
          .loc[settings].round(3).to_string())

    tc = t[t["eval_mask_rate"] == 0.0].set_index("setting")["macro_f1_mean"]
    if {"random", "grouped"} <= set(tc.index):
        print(f"\n=== Source leakage ===\n  random {tc['random']:.3f} -> grouped {tc['grouped']:.3f}  "
              f"(drop {tc['random'] - tc['grouped']:+.3f})")
    print(f"\nSaved results to {args.results_dir}/" + (f", models to {args.save_model}/" if args.save_model else ""))


if __name__ == "__main__":
    main()
