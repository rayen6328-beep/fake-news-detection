"""
explain.py - WHICH WORDS made the Transformer say "fake" or "real"?
====================================================================

Run this AFTER transformer.py has saved models:

    python src/explain.py --transformer-dir models
    (add --quick for a faster, rougher run)

For every saved model, on its own test headlines, it gives every word a
score with four methods:

  attention_cls      How much the [CLS] summary token LOOKS AT each word in
                     the last layer. Cheap, but looking is not the same as
                     using - often unreliable.
  attention_rollout  Same idea, followed through all layers.
  ig                 Integrated Gradients: slowly "fade in" each word from
                     [MASK] to the real word and add up how much the
                     fake-vs-real score moves.  + = pushes towards FAKE,
                     - = pushes towards REAL.
  occlusion          Replace one word at a time with [MASK] and see how much
                     the fake-vs-real score changes. Simple and direct.

Then it answers five questions:
  1. Which words signal fake / real news?                    -> top_words.csv, top_words_<exp>.png
  2. Which method is FAITHFUL? Remove the top-k words a        -> faithfulness.csv, faithfulness.png
     method calls important: the prediction should change
     much more than when removing random words.
  3. Are explanations stable across seeds?                    -> stability_across_seeds.csv
  4. Do the four methods agree?                               -> method_agreement.csv
  5. Do the experiments rely on the same words?               -> experiment_agreement.csv
Plus examples.html: coloured headlines, a way to SHOW users why a headline
looks fake (brief item 2: teaching users to judge truthfulness).
"""
from __future__ import annotations

import argparse
import html
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

# We reuse the data and model code from transformer.py
from transformer import (MASK, PAD, Vocab, build_model, get_device, load_fakenewsnet,
                         tokenize, trim)

METHODS = ("attention_cls", "attention_rollout", "ig", "occlusion")
SIGNED = ("ig", "occlusion")          # these have a direction: + fake, - real
TOP_K = (1, 2, 3, 5)                  # how many words to remove in the faithfulness test


# =============================================================================
# THE FOUR METHODS (each returns a score per word: shape (headlines, words))
# =============================================================================
def fake_margin(logits: torch.Tensor) -> torch.Tensor:
    """score(fake) - score(real): > 0 means the model leans towards FAKE."""
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def attention_scores(model, ids: torch.Tensor):
    """Methods 1 and 2: last-layer [CLS] attention and attention rollout."""
    model.set_store_attention(True)
    model(ids)
    layers = [blk.last_attn.mean(dim=1) for blk in model.blocks]   # average over heads
    cls = layers[-1][:, 0, 1:]                                      # [CLS] row, word columns

    identity = torch.eye(layers[0].shape[-1], device=ids.device)
    rollout = None
    for a in layers:                       # + identity because of residual connections
        a = 0.5 * a + 0.5 * identity
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a if rollout is None else a @ rollout
    model.set_store_attention(False)
    return cls, rollout[:, 0, 1:]


def integrated_gradients(model, ids: torch.Tensor, steps: int) -> torch.Tensor:
    """Method 3: go from all-[MASK] to the real headline in `steps` small steps
    and add up the gradients of the fake-vs-real score."""
    pad = ids == PAD
    with torch.no_grad():
        emb = model.embed(ids)
        base = model.tok.weight[MASK].expand_as(emb).clone()
        base[pad] = emb[pad]                                   # padding stays padding
    diff = emb - base
    grad_sum = torch.zeros_like(emb)
    for k in range(steps):
        point = (base + (k + 0.5) / steps * diff).requires_grad_(True)
        score = fake_margin(model.forward_embeddings(point, pad)).sum()
        grad_sum += torch.autograd.grad(score, point)[0]
    attr = (diff * grad_sum / steps).sum(dim=-1)
    return attr.masked_fill(pad, 0.0).detach()


@torch.no_grad()
def occlusion(model, ids: torch.Tensor) -> torch.Tensor:
    """Method 4: hide one word at a time; how much does the fake score drop?"""
    pad = ids == PAD
    base = fake_margin(model(ids))
    scores = torch.zeros(ids.shape, device=ids.device)
    for j in range(ids.shape[1]):
        if pad[:, j].all():
            continue
        hidden = ids.clone()
        hidden[~pad[:, j], j] = MASK
        scores[:, j] = base - fake_margin(model(hidden))
    return scores.masked_fill(pad, 0.0)


@torch.no_grad()
def faithfulness(model, ids: torch.Tensor, scores: dict[str, torch.Tensor], seed: int) -> list[dict]:
    """Remove the k words each method finds most important (towards the
    PREDICTED class) and measure how much the model's confidence drops.
    A faithful method causes a bigger drop than removing random words."""
    pad = ids == PAD
    prob = model(ids).softmax(-1)
    pred = prob.argmax(1)
    p_pred = prob.gather(1, pred[:, None])[:, 0]
    direction = torch.where(pred == 1, 1.0, -1.0)[:, None]     # fake -> +, real -> -

    gen = torch.Generator().manual_seed(seed)
    ranking = {m: (s * direction if m in SIGNED else s) for m, s in scores.items()}
    ranking["random"] = torch.rand(ids.shape, generator=gen).to(ids.device)

    rows = []
    for method, r in ranking.items():
        r = r.masked_fill(pad, float("-inf"))
        for k in TOP_K:
            top = r.topk(min(k, ids.shape[1]), dim=1).indices
            remove = torch.zeros_like(pad).scatter(1, top, True) & ~pad
            p_new = model(ids.masked_fill(remove, MASK)).softmax(-1).gather(1, pred[:, None])[:, 0]
            rows.append({"method": method, "k": k, "drop": (p_pred - p_new).sum().item(), "n": len(ids)})
    return rows


# =============================================================================
# EXPLAIN ONE SAVED MODEL
# =============================================================================
def run_name(ck: dict) -> str:
    return "_".join(str(x) for x in (ck["experiment"], f"seed{ck['seed']}", ck["fold"]) if x)


def explain_one_model(path: Path, args, device, data_cache: dict):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    data_dir = str(args.data_dir or ck["data_dir"])
    if data_dir not in data_cache:
        data_cache[data_dir] = load_fakenewsnet(Path(data_dir))
    df = data_cache[data_dir]

    test_rows = np.array(ck["test_idx"])
    if len(test_rows) > args.max_samples:                  # explaining fewer headlines is faster
        test_rows = np.sort(np.random.default_rng(ck["seed"]).choice(test_rows, args.max_samples, replace=False))
    texts = df["text"].iloc[test_rows].tolist()
    labels = df["label"].iloc[test_rows].to_numpy()

    vocab = Vocab(ck["vocab"])
    max_len = ck["model_config"]["max_len"]
    all_ids = torch.tensor(vocab.encode(texts, max_len), device=device)
    model = build_model(ck["model_config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    info = {"run": run_name(ck), "experiment": ck["experiment"], "fold": ck["fold"],
            "setting": f"{ck['experiment']} {ck['fold']}".strip(), "seed": ck["seed"]}
    token_rows, faith_rows, examples = [], [], []
    for start in range(0, len(texts), args.batch_size):
        ids = trim(all_ids[start:start + args.batch_size])
        with torch.no_grad():
            prob_fake = model(ids).softmax(-1)[:, 1].cpu().numpy()
        cls, roll = attention_scores(model, ids)
        scores = {"attention_cls": cls, "attention_rollout": roll,
                  "ig": integrated_gradients(model, ids, args.ig_steps),
                  "occlusion": occlusion(model, ids)}
        faith_rows += [{**info, **r} for r in faithfulness(model, ids, scores, ck["seed"] + start)]

        np_scores = {m: s.cpu().numpy() for m, s in scores.items()}
        for i in range(len(ids)):
            row_id = start + i
            words = tokenize(texts[row_id])[:max_len]
            for j, word in enumerate(words):
                token_rows.append({**info, "headline": int(test_rows[row_id]), "position": j, "word": word,
                                   **{m: float(np_scores[m][i, j]) for m in METHODS}})
            examples.append({**info, "text": texts[row_id], "label": int(labels[row_id]),
                             "prob_fake": float(prob_fake[i]), "words": words,
                             "ig": np_scores["ig"][i, :len(words)].tolist()})

    print(f"  {path.name:42s} explained {len(texts)} headlines")
    return token_rows, faith_rows, examples


# =============================================================================
# SUMMARIES, PLOTS AND THE EXAMPLES PAGE
# =============================================================================
def mean_pairwise_spearman(vectors: list[np.ndarray]) -> float:
    """Average rank correlation of every pair: 1 = same order, 0 = unrelated."""
    if len(vectors) < 2:
        return float("nan")
    return float(np.nanmean([spearmanr(a, b).correlation for a, b in itertools.combinations(vectors, 2)]))


def word_table(tokens: pd.DataFrame, by: list[str], min_count: int) -> pd.DataFrame:
    """Average score of every word (only words seen at least `min_count` times)."""
    table = tokens.groupby(by + ["word"])[list(METHODS)].mean()
    table["count"] = tokens.groupby(by + ["word"]).size()
    return table[table["count"] >= min_count].reset_index()


def stability(tokens: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """Do different SEEDS (same experiment, same fold) rank the words the same way?"""
    words = word_table(tokens, ["experiment", "fold", "run"], min_count)
    rows = []
    for (exp, fold), g in words.groupby(["experiment", "fold"], sort=False):
        runs = g["run"].unique()
        common = set.intersection(*(set(g[g["run"] == r]["word"]) for r in runs))
        for m in METHODS:
            vectors = [g[(g["run"] == r) & g["word"].isin(common)].sort_values("word")[m].to_numpy() for r in runs]
            rows.append({"experiment": exp, "fold": fold, "method": m, "n_seeds": len(runs),
                         "n_common_words": len(common), "mean_pairwise_spearman": mean_pairwise_spearman(vectors)})
    return pd.DataFrame(rows)


def method_agreement(tokens: pd.DataFrame) -> pd.DataFrame:
    """Within each headline: do two methods find the same words important?
    (We compare the SIZE of the scores, ignoring the + / - direction.)"""
    sizes = tokens.assign(**{m: tokens[m].abs() for m in SIGNED})
    rows = []
    for exp, g in sizes.groupby("experiment", sort=False):
        groups = [h for _, h in g.groupby(["run", "headline"]) if len(h) >= 3]
        for a, b in itertools.combinations(METHODS, 2):
            rho = [spearmanr(h[a], h[b]).correlation for h in groups]
            rows.append({"experiment": exp, "method_a": a, "method_b": b, "spearman": float(np.nanmean(rho))})
    return pd.DataFrame(rows)


def make_plots(top_words: pd.DataFrame, faith: pd.DataFrame, out_dir: Path, n_words: int) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")                     # save to files, no window
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed - skipping plots (pip install matplotlib)")
        return

    for setting, g in top_words.groupby("setting", sort=False):
        fake = g.nlargest(n_words, "ig")
        real = g.nsmallest(n_words, "ig")
        both = pd.concat([real.iloc[::-1], fake.iloc[::-1]])
        fig, ax = plt.subplots(figsize=(7, 0.28 * len(both) + 1.5))
        ax.barh(both["word"], both["ig"], color=["#c0392b" if v > 0 else "#2e6da4" for v in both["ig"]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("average Integrated Gradients  (<- real | fake ->)")
        ax.set_title(f"Words that push towards fake (red) or real (blue) - {setting}")
        fig.tight_layout()
        fig.savefig(out_dir / f"top_words_{setting.replace('->', '-to-').replace(' ', '_')}.png", dpi=150)
        plt.close(fig)

    curve = faith.groupby(["method", "k"])["avg_drop"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for method in curve.columns:
        style = dict(linestyle="--", color="grey") if method == "random" else {}
        ax.plot(curve.index, curve[method], marker="o", label=method, **style)
    ax.set_xticks(list(curve.index))
    ax.set_xlabel("number of top words removed (k)")
    ax.set_ylabel("drop in confidence of the prediction")
    ax.set_title("Faithfulness: higher = the method found words the model really uses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "faithfulness.png", dpi=150)
    plt.close(fig)


def write_examples_page(examples: list[dict], out_path: Path, per_model: int) -> None:
    """An HTML page with coloured headlines: red words push towards FAKE, blue towards REAL."""
    rng = np.random.default_rng(0)
    first_runs = {}
    for e in examples:                              # one model (lowest seed) per experiment + fold
        key = (e["experiment"], e["fold"])
        first_runs.setdefault(key, e["run"])
    blocks = []
    for (exp, fold), run in first_runs.items():
        pool = [e for e in examples if e["run"] == run and len(e["words"]) >= 3]
        chosen = [pool[i] for i in rng.choice(len(pool), min(per_model, len(pool)), replace=False)]
        items = []
        for e in chosen:
            biggest = max(1e-9, max(abs(v) for v in e["ig"]))
            spans = []
            for word, v in zip(e["words"], e["ig"]):
                alpha = min(1.0, abs(v) / biggest) * 0.75
                colour = f"rgba(192,57,43,{alpha:.2f})" if v > 0 else f"rgba(46,109,164,{alpha:.2f})"
                spans.append(f'<span style="background:{colour}" title="{v:+.3f}">{html.escape(word)}</span>')
            truth = "FAKE" if e["label"] else "REAL"
            guess = "FAKE" if e["prob_fake"] >= 0.5 else "REAL"
            mark = "correct" if truth == guess else "wrong"
            items.append(f'<li><div class="h">{" ".join(spans)}</div><div class="m">truth: <b>{truth}</b> · '
                         f'model: <b>{guess}</b> ({e["prob_fake"]:.0%} fake) · <span class="{mark}">{mark}</span></div></li>')
        title = f"{exp} {fold}".strip()
        blocks.append(f"<h2>{html.escape(title)} <small>({html.escape(run)})</small></h2><ul>{''.join(items)}</ul>")

    out_path.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Fake news explanations</title><style>
body{{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}}
li{{margin:.9em 0;list-style:none}} .h span{{padding:2px 3px;border-radius:3px;line-height:1.9}}
.m{{font-size:.85em;color:#555}} .correct{{color:#1e8449}} .wrong{{color:#c0392b}} small{{color:#888;font-weight:normal}}
.key span{{padding:2px 6px;border-radius:3px}}</style></head><body>
<h1>Why did the model call a headline fake?</h1>
<p class="key">Word colours come from Integrated Gradients:
<span style="background:rgba(192,57,43,.6)">red = pushes towards FAKE</span>
<span style="background:rgba(46,109,164,.6)">blue = pushes towards REAL</span>.
Stronger colour = stronger effect. Hover a word to see its score.</p>
{''.join(blocks)}</body></html>""", encoding="utf-8")


# =============================================================================
# MAIN PROGRAM
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transformer-dir", type=Path, default=Path("models"), help="folder with the saved .pt models")
    p.add_argument("--data-dir", type=Path, default=None, help="use this data folder instead of the saved one")
    p.add_argument("--out-dir", type=Path, default=Path("explanations"))
    p.add_argument("--max-samples", type=int, default=500, help="max test headlines explained per model")
    p.add_argument("--ig-steps", type=int, default=32, help="steps for Integrated Gradients")
    p.add_argument("--min-count", type=int, default=5, help="ignore words seen fewer times than this")
    p.add_argument("--top-words", type=int, default=12, help="words per side in the plots")
    p.add_argument("--examples", type=int, default=8, help="headlines per model in examples.html")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--quick", action="store_true", help="faster, rougher run")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.quick:
        args.max_samples, args.ig_steps = 150, 8
    return args


def main():
    args = parse_args()
    device = get_device(args.device)
    model_files = sorted(args.transformer_dir.glob("*.pt"))
    if not model_files:
        raise SystemExit(f"No models found in {args.transformer_dir}/. Run transformer.py with --save-model first.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Explaining {len(model_files)} models with: {', '.join(METHODS)}\n")

    token_rows, faith_rows, examples, cache = [], [], [], {}
    for path in model_files:
        t, f, e = explain_one_model(path, args, device, cache)
        token_rows += t
        faith_rows += f
        examples += e

    tokens = pd.DataFrame(token_rows)
    tokens.to_csv(args.out_dir / "word_scores_per_headline.csv", index=False)

    # 1. words that signal fake / real (averaged over seeds)
    top_words = word_table(tokens, ["setting"], args.min_count)
    order = {s: i for i, s in enumerate(dict.fromkeys(tokens["setting"]))}
    top_words = top_words.sort_values(["setting", "ig"], ascending=[True, False],
                                      key=lambda c: c.map(order) if c.name == "setting" else c)
    top_words.to_csv(args.out_dir / "top_words.csv", index=False)

    # 2. faithfulness
    faith = pd.DataFrame(faith_rows).groupby(["experiment", "method", "k"], sort=False)[["drop", "n"]].sum().reset_index()
    faith["avg_drop"] = faith["drop"] / faith["n"]
    faith = faith.drop(columns=["drop", "n"])
    faith.to_csv(args.out_dir / "faithfulness.csv", index=False)

    # 3-5. stability, method agreement, experiment agreement
    stab = stability(tokens, args.min_count)
    stab.to_csv(args.out_dir / "stability_across_seeds.csv", index=False)
    agree = method_agreement(tokens)
    agree.to_csv(args.out_dir / "method_agreement.csv", index=False)
    exp_words = top_words.pivot(index="word", columns="setting", values="ig")[list(order)].dropna()
    exp_agree = exp_words.corr(method="spearman")
    exp_agree.to_csv(args.out_dir / "experiment_agreement.csv")

    make_plots(top_words, faith, args.out_dir, args.top_words)
    write_examples_page(examples, args.out_dir / "examples.html", args.examples)

    # ---- readable report
    pd.set_option("display.width", 160)
    print("\n=== QUESTION 1: words that push towards FAKE / REAL (Integrated Gradients) ===")
    for setting, g in top_words.groupby("setting", sort=False):
        fake = ", ".join(g.nlargest(8, "ig")["word"])
        real = ", ".join(g.nsmallest(8, "ig")["word"])
        print(f"  [{setting}]\n     fake: {fake}\n     real: {real}")

    print("\n=== QUESTION 2: faithfulness - confidence drop after removing the top-k words ===")
    print("    (higher = better; every method should beat 'random')")
    print(faith.groupby(["method", "k"])["avg_drop"].mean().unstack("k").round(3).to_string())

    print("\n=== QUESTION 3: same word ranking across seeds? (Spearman: 1 = identical) ===")
    print(stab.groupby(["experiment", "method"], sort=False)["mean_pairwise_spearman"].mean()
          .unstack("method").round(3).to_string())

    print("\n=== QUESTION 4: do the methods agree? (mean Spearman within a headline) ===")
    print(agree.groupby(["method_a", "method_b"])["spearman"].mean().round(3).to_string())

    print("\n=== QUESTION 5: do the experiments use the same words? (Integrated Gradients, Spearman) ===")
    print(exp_agree.round(3).to_string())
    print(f"\nAll tables, plots and examples.html saved in {args.out_dir}/")


if __name__ == "__main__":
    main()
