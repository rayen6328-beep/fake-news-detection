"""Predict whether a headline is fake or real with a saved model, and show
which words pushed the prediction (integrated gradients).

Usage:
    python src/predict.py "BREAKING: Celebrity couple secretly split"
    python src/predict.py                      (type headlines one by one)
    python src/predict.py --model models/masked_seed43.pt "some headline"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from explain import integrated_gradients
from transformer import Vocab, build_model, tokenize


def load(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, Vocab(ck["vocab"]), ck["model_config"]["max_len"]


def predict(model, vocab: Vocab, max_len: int, headline: str, top: int = 3) -> None:
    words = tokenize(headline)[:max_len]
    if not words:
        print("  (no words found)\n")
        return
    ids = torch.tensor(vocab.encode([headline], max_len))[:, :len(words)]
    with torch.no_grad():
        p_fake = model(ids).softmax(-1)[0, 1].item()
    attr = integrated_gradients(model, ids, steps=32)[0].tolist()

    verdict = "FAKE" if p_fake >= 0.5 else "REAL"
    print(f"  -> {verdict}  ({p_fake:.0%} fake)")
    ranked = sorted(zip(words, attr), key=lambda t: t[1])
    towards_fake = [f"{w} ({v:+.2f})" for w, v in reversed(ranked) if v > 0][:top]
    towards_real = [f"{w} ({v:+.2f})" for w, v in ranked if v < 0][:top]
    print(f"     towards fake: {', '.join(towards_fake) or '-'}")
    print(f"     towards real: {', '.join(towards_real) or '-'}")
    unknown = [w for w in words if w not in vocab.stoi]
    if unknown:
        print(f"     unknown words (not seen in training): {', '.join(unknown)}")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("headline", nargs="*", help="headline to check (leave empty to type several)")
    p.add_argument("--model", type=Path, default=Path("models/random_seed42.pt"))
    args = p.parse_args()
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model} (run transformer.py --save-model models first)")

    model, vocab, max_len = load(args.model)
    print(f"Model: {args.model}\n")
    if args.headline:
        predict(model, vocab, max_len, " ".join(args.headline))
        return
    print("Type a headline and press Enter (empty line to quit).")
    while True:
        try:
            headline = input("> ").strip()
        except EOFError:
            break
        if not headline:
            break
        predict(model, vocab, max_len, headline)


if __name__ == "__main__":
    main()
