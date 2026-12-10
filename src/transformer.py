"""
transformer.py - Detect fake news headlines with a Transformer.
================================================================

DATA
----
FakeNewsNet (Shu et al., 2020) - https://github.com/KaiDMML/FakeNewsNet
Four CSV files in data/raw/ (columns: id, news_url, title, tweet_ids):
    politifact_fake.csv  politifact_real.csv   political news, checked by PolitiFact
    gossipcop_fake.csv   gossipcop_real.csv    celebrity news, checked by GossipCop
We use the TITLE (headline) as input and predict: fake (1) or real (0).

WHAT THIS SCRIPT DOES
---------------------
Trains a small Transformer (and a simple baseline for comparison) in four
ways, each answering a different question:

   random   Shuffle all headlines and split them into train / validation / test.
            -> How well can we detect fake news in the easiest setting?

   grouped  Split by NEWS WEBSITE: a website is either in train or in test,
            never both. -> Does the model detect fake CONTENT, or has it just
            memorised which websites publish fake news? (source leakage)

   masked   Like random, but during training 25 % of the words are randomly
            hidden with a [MASK] token. -> Is the model more robust when
            words are missing or changed?

   cross    Train on one topic and test on the other:
            gossip -> politics and politics -> gossip.
            -> Does a fake-news detector work on a new kind of news?

Every model is tested on clean headlines AND with 10 / 25 / 50 % of the words
hidden. Everything runs for several seeds (e.g. 42 43 44) so we can report
mean ± std.

The BASELINE is TF-IDF + logistic regression: a classic, fast method that
only counts words. If the Transformer can't beat it, the Transformer is not
worth its extra cost - an important point for the report.

HOW TO RUN
----------
    python src/transformer.py --experiments random grouped masked cross --seeds 42 43 44 --save-model models
    (add --quick for a fast trial run)

Sections of this file:
    1. Settings and helpers
    2. Loading and cleaning the data
    3. Turning text into numbers (tokenizer)
    4. The model
    5. Training and testing
    6. Splitting the data for each experiment
    7. The baseline
    8. Main program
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
EVAL_MASK_RATES = (0.0, 0.1, 0.25, 0.5)   # fraction of test words hidden during evaluation
DATASETS = ("politifact", "gossipcop")


# =============================================================================
# 1. SETTINGS AND HELPERS
# =============================================================================
def set_seed(seed: int) -> None:
    """Fix all random number generators so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    """Use the graphics card (GPU) if there is one, otherwise the processor (CPU)."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_name(text: str) -> str:
    """Make a string safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text))


# =============================================================================
# 2. LOADING AND CLEANING THE DATA
# =============================================================================
def fix_mojibake(text: str) -> str:
    """Repair broken characters such as 'â€™' (should be ’).

    They appear when UTF-8 text was read with the wrong encoding.
    """
    if "â" in text or "Ã" in text:
        try:
            return text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
    return text


def website_of(url, row_id: str) -> str:
    """'https://www.dailymail.co.uk/news/...' -> 'dailymail.co.uk'.

    Rows without a URL get their own unique name, so they never end up in
    the same group as anything else.
    """
    if not isinstance(url, str) or not url.strip():
        return f"unknown:{row_id}"
    host = re.sub(r"^[a-z]+://", "", url.strip().lower()).split("/")[0]
    return host.removeprefix("www.") or f"unknown:{row_id}"


def load_fakenewsnet(data_dir: Path) -> pd.DataFrame:
    """Read the four FakeNewsNet CSV files and return ONE clean table.

    Columns of the result:
        text      the headline
        label     1 = fake, 0 = real
        dataset   'politifact' or 'gossipcop'
        source    the website the news came from
        n_tweets  how many tweets shared it (how much users spread it)
    """
    parts = []
    for dataset in DATASETS:
        for kind, label in (("fake", 1), ("real", 0)):
            path = Path(data_dir) / f"{dataset}_{kind}.csv"
            if not path.exists():
                raise SystemExit(f"Missing data file: {path}\n"
                                 "Put the four FakeNewsNet CSV files in that folder.")
            part = pd.read_csv(path, dtype=str)
            part["label"], part["dataset"] = label, dataset
            parts.append(part)
    df = pd.concat(parts, ignore_index=True)

    # --- clean the headlines
    df["text"] = df["title"].fillna("").map(fix_mojibake).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0]                     # no headline -> nothing to learn

    # --- remove duplicates: the same headline twice in one dataset.
    # If it is labelled BOTH fake and real, we can't trust it, so drop it completely.
    key = df["dataset"] + "|" + df["text"].str.lower()
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    df = df[~conflicting]
    df = df[~key[~conflicting].duplicated()]

    df["source"] = [website_of(u, i) for u, i in zip(df["news_url"], df["id"])]
    df["n_tweets"] = df["tweet_ids"].fillna("").map(lambda s: len(s.split()))
    df = df.sort_values("id", kind="stable").reset_index(drop=True)   # same order every time
    return df[["id", "text", "label", "dataset", "source", "n_tweets"]]


# =============================================================================
# 3. TURNING TEXT INTO NUMBERS
# =============================================================================
# A Transformer can't read letters. We split each headline into TOKENS
# (words and some punctuation) and give every known word a number.
#
#   "BREAKING: Obama to pay $400 million!"
#   -> ['breaking', ':', 'obama', 'to', 'pay', '$', '400', 'million', '!']
#   -> [   57,      9,    812,    4,   330,   41,   977,    229,     12 ]
#
# We keep ':' '!' '?' '"' '$' because fake headlines often use them
# ("BREAKING:", "You won't believe ...!").
# =============================================================================
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?:\"$%]")
PAD, UNK, MASK = 0, 1, 2                 # special token numbers
SPECIALS = ["[PAD]", "[UNK]", "[MASK]"]  # [PAD] fills short headlines, [UNK] = unknown word


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class Vocab:
    """The word list: word <-> number. Built from the TRAINING headlines only."""

    def __init__(self, words: list[str]):
        self.itos = list(words)                          # index -> word
        self.stoi = {w: i for i, w in enumerate(self.itos)}  # word -> index

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts, min_freq: int = 2, max_size: int = 30000) -> "Vocab":
        """Keep words seen at least `min_freq` times (rare words become [UNK])."""
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls(SPECIALS + words)

    def encode(self, texts, max_len: int) -> np.ndarray:
        """Headlines -> a table of numbers, shape (n_headlines, max_len), padded with [PAD]."""
        ids = np.full((len(texts), max_len), PAD, dtype=np.int64)
        for i, text in enumerate(texts):
            tokens = tokenize(text)[:max_len]
            ids[i, :len(tokens)] = [self.stoi.get(t, UNK) for t in tokens]
        return ids


@dataclass
class TextData:
    """Keeps the token numbers and the labels of a dataset together."""
    ids: torch.Tensor     # (n, max_len)
    y: torch.Tensor       # (n,)  1 = fake, 0 = real

    def __len__(self) -> int:
        return self.ids.shape[0]

    def subset(self, idx) -> "TextData":
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.ids.device)
        return TextData(self.ids[idx], self.y[idx])

    def batch(self, start: int, end: int) -> "TextData":
        return TextData(self.ids[start:end], self.y[start:end])


def trim(ids: torch.Tensor) -> torch.Tensor:
    """Cut off columns that are padding in every row -> faster."""
    longest = int((ids != PAD).sum(1).max().item()) if len(ids) else 1
    return ids[:, :max(longest, 1)]


def mask_words(ids: torch.Tensor, rate: float, generator=None) -> torch.Tensor:
    """Hide a random `rate` fraction of the real words by replacing them with [MASK]."""
    if rate <= 0:
        return ids
    hide = (torch.rand(ids.shape, generator=generator) < rate).to(ids.device) & (ids != PAD)
    return ids.masked_fill(hide, MASK)


# =============================================================================
# 4. THE MODEL
# =============================================================================
#
#   headline tokens        embeddings + position      Transformer layers      prediction
#   [CLS] breaking : ...  ->  one vector per token  ->  attention       ->  read CLS -> fake / real
#
# * Each word number is turned into a vector (embedding).
# * A position vector is added, so the model knows the word ORDER.
# * [CLS] is an extra "summary" token; we make the prediction from it.
# =============================================================================
class Block(nn.Module):
    """One Transformer layer: attention + a small feed-forward network."""

    def __init__(self, d: int, heads: int, dropout: float, ff_mult: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d * ff_mult, d))
        self.drop = nn.Dropout(dropout)
        self.store_attn = False                  # explain.py switches this on
        self.last_attn: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        # key_padding_mask: padding tokens can't be looked at
        a, w = self.attn(h, h, h, key_padding_mask=pad_mask,
                         need_weights=self.store_attn, average_attn_weights=False)
        if self.store_attn:
            self.last_attn = w.detach()          # (batch, heads, tokens, tokens)
        x = x + self.drop(a)                     # residual connection: add, don't replace
        return x + self.drop(self.ff(self.ln2(x)))


class NewsTransformer(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, n_out: int = 2, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1, ff_mult: int = 2):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)   # +1 for [CLS]
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, dropout, ff_mult) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)    # 2 outputs: score for "real", score for "fake"

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Step 1: token numbers -> word vectors."""
        return self.tok(ids)

    def forward_embeddings(self, emb: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Step 2: word vectors -> prediction. (explain.py uses this step directly.)"""
        b, length, _ = emb.shape
        x = torch.cat([self.cls.expand(b, -1, -1), emb], 1) + self.pos[:, :length + 1]
        x = self.emb_drop(x)
        cls_pad = torch.zeros(b, 1, dtype=torch.bool, device=pad_mask.device)
        pad_full = torch.cat([cls_pad, pad_mask], 1)       # [CLS] is never padding
        for blk in self.blocks:
            x = blk(x, pad_full)
        return self.head(self.norm(x[:, 0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Both steps. This runs when you call model(ids)."""
        return self.forward_embeddings(self.embed(ids), ids == PAD)

    def set_store_attention(self, on: bool) -> None:
        for b in self.blocks:
            b.store_attn = on
            b.last_attn = None


def build_model(cfg: dict) -> NewsTransformer:
    """Create a model from a settings dictionary (also used by explain.py)."""
    return NewsTransformer(cfg["vocab_size"], cfg["max_len"], 2, cfg["d_model"],
                           cfg["n_heads"], cfg["n_layers"], cfg["dropout"], cfg["ff_mult"])


# =============================================================================
# 5. TRAINING AND TESTING
# =============================================================================
@torch.no_grad()
def predict_proba(model: nn.Module, data: TextData, batch_size: int = 512,
                  mask_rate: float = 0.0, seed: int = 0) -> np.ndarray:
    """Probability that each headline is FAKE (optionally with some words hidden)."""
    model.eval()                                  # turns off dropout
    gen = torch.Generator().manual_seed(seed)     # same hidden words every time -> fair comparison
    probs = []
    for start in range(0, len(data), batch_size):
        ids = trim(data.ids[start:start + batch_size])
        ids = mask_words(ids, mask_rate, gen)
        probs.append(model(ids).softmax(-1)[:, 1])
    return torch.cat(probs).cpu().numpy()


def compute_metrics(prob_fake: np.ndarray, y: np.ndarray) -> dict:
    """Scores (all: higher = better, 1.0 = perfect).

    accuracy        share of headlines classified correctly. Misleading when
                    classes are unbalanced (GossipCop is ~75 % real!).
    macro_f1        average F1 of the fake and the real class -> our MAIN score.
    roc_auc         how well fake news is ranked above real news (0.5 = guessing).
    fake_precision  of the headlines flagged as fake, how many really are fake.
    fake_recall     of all fake headlines, how many we caught.
    """
    pred = (prob_fake >= 0.5).astype(int)
    m = {"accuracy": accuracy_score(y, pred),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
         "fake_precision": precision_score(y, pred, pos_label=1, zero_division=0),
         "fake_recall": recall_score(y, pred, pos_label=1, zero_division=0)}
    try:
        m["roc_auc"] = roc_auc_score(y, prob_fake)
    except ValueError:                            # only one class in the test set
        m["roc_auc"] = float("nan")
    return m


def class_weights(y: torch.Tensor) -> torch.Tensor:
    """Give the rarer class (usually fake) more weight, so the model doesn't
    just say 'real' every time."""
    counts = torch.bincount(y, minlength=2).float().clamp(min=1)
    return (counts.sum() / (2 * counts)).to(y.device)


def train_model(model: nn.Module, train: TextData, val: TextData, args, mask_rate: float):
    """Train with mini-batches and EARLY STOPPING.

    One EPOCH = one pass over all training headlines. After each epoch we
    measure the loss on the VALIDATION headlines; if it hasn't improved for
    `patience` epochs we stop and keep the best model (prevents overfitting).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = class_weights(train.y)
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()                             # turns dropout on
        order = torch.randperm(len(train))        # shuffle every epoch
        for start in range(0, len(train), args.batch_size):
            b = train.subset(order[start:start + args.batch_size].numpy())
            ids = mask_words(trim(b.ids), mask_rate)   # 'masked' experiment: hide random words
            loss = F.cross_entropy(model(ids), b.y, weight=weights)
            optimizer.zero_grad(set_to_none=True)  # 1. clear old gradients
            loss.backward()                        # 2. compute new gradients
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()                       # 3. update the weights

        p = torch.tensor(predict_proba(model, val), device=val.y.device).clamp(1e-6, 1 - 1e-6)
        val_loss = F.nll_loss(torch.stack([1 - p, p], 1).log(), val.y, weight=weights).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break                              # early stopping
    if best_state is not None:
        model.load_state_dict(best_state)          # go back to the best epoch
    return model, best_epoch


# =============================================================================
# 6. SPLITTING THE DATA FOR EACH EXPERIMENT
# =============================================================================
#   train       headlines the model learns from
#   validation  headlines used to decide when to stop training
#   test        headlines kept aside until the end for the final score
# =============================================================================
def random_split(idx: np.ndarray, held_out: float, seed: int, strata: np.ndarray):
    """Random split that keeps the same mix of fake/real and politics/gossip on both sides."""
    return train_test_split(idx, test_size=held_out, random_state=seed, stratify=strata[idx])


def website_split(idx: np.ndarray, held_out: float, seed: int, sources: np.ndarray):
    """Put whole WEBSITES aside until about `held_out` of the rows are held out.

    Very big websites are skipped, so one site can't fill the whole test set.
    """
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
    """Return a list of (fold_name, train_rows, val_rows, test_rows)."""
    idx = np.arange(len(df))
    strata = (df["dataset"] + "_" + df["label"].astype(str)).to_numpy()
    val_share = args.val_size / (1 - args.test_size)      # val size as a share of what's left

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


# =============================================================================
# 7. THE BASELINE: TF-IDF + LOGISTIC REGRESSION
# =============================================================================
def run_baseline(df: pd.DataFrame, train_rows, test_rows, seed: int) -> dict:
    """Counts words and word pairs (TF-IDF) and fits a linear model on them.

    It can't understand word order or context - only which words appear.
    """
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectorizer.fit_transform(df["text"].iloc[train_rows])
    x_test = vectorizer.transform(df["text"].iloc[test_rows])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(x_train, df["label"].iloc[train_rows])
    return compute_metrics(clf.predict_proba(x_test)[:, 1], df["label"].iloc[test_rows].to_numpy())


# =============================================================================
# 8. MAIN PROGRAM
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data and experiments")
    g.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="folder with the 4 FakeNewsNet CSVs")
    g.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    g.add_argument("--seeds", nargs="+", type=int, default=[42])
    g.add_argument("--save-model", type=Path, nargs="?", const=Path("models"), default=None,
                   help="folder to save one model file per run")
    g.add_argument("--results-dir", type=Path, default=Path("results"))
    g.add_argument("--test-size", type=float, default=0.2, help="share of headlines for testing")
    g.add_argument("--val-size", type=float, default=0.15, help="share of headlines for validation")
    g.add_argument("--mask-rate", type=float, default=0.25, help="share of words hidden in 'masked'")
    g.add_argument("--no-baseline", action="store_true", help="skip the TF-IDF baseline")
    g.add_argument("--quick", action="store_true", help="fast trial run: few epochs")

    g = p.add_argument_group("model and training")
    g.add_argument("--max-len", type=int, default=40, help="max words per headline")
    g.add_argument("--min-freq", type=int, default=2, help="words rarer than this become [UNK]")
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--patience", type=int, default=4, help="stop after this many epochs without improvement")
    g.add_argument("--batch-size", type=int, default=128)
    g.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--d-model", type=int, default=128, help="size of each word vector")
    g.add_argument("--n-heads", type=int, default=4, help="attention heads per layer")
    g.add_argument("--n-layers", type=int, default=2, help="number of Transformer layers")
    g.add_argument("--ff-mult", type=int, default=2)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--device", default="auto", help="auto, cpu or cuda")
    args = p.parse_args()
    if args.quick:
        args.epochs, args.patience = 4, 2
    return args


def describe_data(df: pd.DataFrame, out_dir: Path) -> None:
    """Print and save a short description of the dataset (useful for the report)."""
    table = (df.groupby("dataset")
               .agg(headlines=("label", "size"), fake=("label", "sum"),
                    websites=("source", "nunique"), median_words=("text", lambda s: s.map(lambda t: len(tokenize(t))).median()),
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

                # -- the vocabulary comes from the TRAINING headlines only (no peeking at the test set)
                vocab = Vocab.build(df["text"].iloc[train_rows], min_freq=args.min_freq)
                ids = torch.tensor(vocab.encode(df["text"].tolist(), args.max_len), device=device)
                data = TextData(ids, torch.tensor(labels, device=device))
                train, val, test = data.subset(train_rows), data.subset(val_rows), data.subset(test_rows)

                # -- build and train a fresh Transformer
                cfg = {"vocab_size": len(vocab), "max_len": args.max_len, "d_model": args.d_model,
                       "n_heads": args.n_heads, "n_layers": args.n_layers,
                       "dropout": args.dropout, "ff_mult": args.ff_mult}
                model = build_model(cfg).to(device)
                train_mask_rate = args.mask_rate if exp == "masked" else 0.0
                model, best_epoch = train_model(model, train, val, args, train_mask_rate)

                # -- test it: clean, then with more and more words hidden
                run_metrics = {}
                for rate in EVAL_MASK_RATES:
                    m = compute_metrics(predict_proba(model, test, mask_rate=rate, seed=seed),
                                        labels[test_rows])
                    run_metrics[str(rate)] = m
                    rows.append({"model": "transformer", **info, "eval_mask_rate": rate, **m,
                                 "best_epoch": best_epoch})

                # -- the baseline on exactly the same split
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

                # -- save everything explain.py needs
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
    """Save the result tables and print a readable summary."""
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
    print("\n=== RESULT 1: test scores (mean ± std over seeds) ===")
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
    print("\n=== RESULT 2: Transformer macro-F1 when part of the words are hidden ===")
    print("    (columns = share of words hidden; a slower drop = a more robust model)")
    print(t.pivot(index="setting", columns="eval_mask_rate", values="macro_f1_mean")
          .loc[settings].round(3).to_string())

    tc = t[t["eval_mask_rate"] == 0.0].set_index("setting")["macro_f1_mean"]
    if {"random", "grouped"} <= set(tc.index):
        print(f"\n=== RESULT 3: source leakage ===\n    macro-F1 random {tc['random']:.3f} -> grouped by website "
              f"{tc['grouped']:.3f}  (drop {tc['random'] - tc['grouped']:+.3f})\n"
              "    A big drop means part of the 'random' score came from recognising websites.")
    print(f"\nTables saved in {args.results_dir}/"
          + (f", models in {args.save_model}/ -> next: python src/explain.py --transformer-dir {args.save_model}"
             if args.save_model else ""))


if __name__ == "__main__":
    main()
