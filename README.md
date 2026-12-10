# Detecting Fake News with an Explainable Transformer

**Course:** B198 End-to-End Data Science Project (Gisma University of Applied Sciences)
**Topic:** Detecting and Mitigating Fake News

This project trains a Transformer to tell **fake** from **real** news headlines, then explains
**which words** made it decide. Four experiments test whether the detector really understands
the *content*, or only takes shortcuts such as recognising the website.

---

## 1. Dataset

**FakeNewsNet** (Shu et al., 2020), <https://github.com/KaiDMML/FakeNewsNet>

| File (in `data/raw/`) | What's inside |
|---|---|
| `politifact_fake.csv`, `politifact_real.csv` | Political news, fact-checked by PolitiFact |
| `gossipcop_fake.csv`, `gossipcop_real.csv` | Celebrity news, fact-checked by GossipCop |

Columns: `id`, `news_url`, `title` (the headline), `tweet_ids` (tweets that shared it).
After cleaning (broken characters fixed, empty and duplicate headlines removed):

| Dataset | Headlines | Fake share | Websites |
|---|---|---|---|
| GossipCop | 20,615 | 23 % | 2,342 |
| PolitiFact | 981 | 43 % | 459 |

> The classes are **unbalanced**: most headlines are real. That's why the main score is
> **macro-F1** (it treats fake and real equally), not accuracy.

## 2. Setup (once)

You need Python 3.9 or newer.

```powershell
pip install -r requirements.txt
```

If installing `torch` fails, use the CPU version:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 3. Run it

**Step 1: train** (about 30–45 minutes on a laptop CPU):

```powershell
python src/transformer.py --experiments random grouped masked cross --seeds 42 43 44 --save-model models
```

**Step 2: explain** (about 10 minutes):

```powershell
python src/explain.py --transformer-dir models
```

In a hurry? Add `--quick` to either command for a fast, rougher trial run.

**Step 3: try your own headline.** A trained model (`models/random_seed42.pt`) is included in the
repository, so this works right after the setup, without training first:

```powershell
python src/predict.py "BREAKING: Celebrity couple secretly split"
```

Leave out the headline to type several in a row. `--model models/masked_seed43.pt` picks another
model. The output shows fake/real, the probability, and the words that pushed each way.

> It judges **how a headline is written**, based on 2017–2018 gossip and political news.
> It does not check facts. Topics or names it never saw in training are unreliable.

## 4. Project layout

```
data/raw/            the 4 FakeNewsNet CSV files                 (input)
src/transformer.py   trains the Transformer + a baseline         -> models/, results/
src/explain.py       explains the models word by word           -> explanations/
src/predict.py       checks any headline you type
models/              one saved model per run (re-creatable)
results/             scores tables
explanations/        word tables, charts and examples.html
requirements.txt     Python packages
```

**The flow:**
```
data/raw/  ->  transformer.py  ->  models/ + results/  ->  explain.py  ->  explanations/
```

---

## 5. Key ideas

### How the Transformer reads a headline

```
"BREAKING: Obama to pay $400 million!"
  -> words:   [CLS] breaking : obama to pay $ 400 million !
  -> each word becomes a vector, plus a vector for its position
  -> attention layers: every word "looks at" every other word
  -> the [CLS] summary token -> fake or real
```

Words seen fewer than 2 times in training become `[UNK]` (unknown). Hidden words become `[MASK]`.

### The four experiments

| Experiment | How the data is split | Question it answers |
|---|---|---|
| `random` | headlines shuffled at random | How well can we detect fake news in the easiest setting? |
| `grouped` | by **website**: each site only in train *or* test | Does the model detect fake *content*, or just recognise fake *websites*? |
| `masked` | random split, 25 % of words hidden while training | Is the model more robust when words are missing? |
| `cross` | train on gossip, test on politics (and the reverse) | Does a detector work on a **new kind** of news? |

Each experiment runs with 3 seeds (42, 43, 44) and reports **mean ± std**, so one lucky run can't
mislead us.

### The baseline

**TF-IDF + logistic regression** only counts which words appear. It's fast and simple. It's
trained on exactly the same splits, so we can see whether the Transformer is worth its extra cost.

### The four explanation methods

| Method | Idea in one sentence | Direction? |
|---|---|---|
| `attention_cls` | How much the summary token *looks at* each word | no |
| `attention_rollout` | Same, followed through all layers | no |
| `ig` (Integrated Gradients) | Fade each word in from `[MASK]` and add up how much the fake score moves | yes: + fake, − real |
| `occlusion` | Hide one word and see how much the fake score drops | yes: + fake, − real |

**Faithfulness test:** remove the top-k words a method calls important. If the method is right,
the model's confidence should drop much more than when removing random words.

---

## 6. Reading the results

### `results/` (from transformer.py)

| File | What's inside |
|---|---|
| `transformer_summary.csv` | mean ± std of every score, per model and experiment. **Start here.** |
| `transformer_runs.csv` | every single run |
| `dataset_summary.csv` | the dataset table above |

| Score | Meaning (higher = better) |
|---|---|
| `macro_f1` | main score: average F1 of the fake and real classes |
| `roc_auc` | how well fake headlines are ranked above real ones (0.5 = guessing) |
| `fake_precision` | of the headlines flagged fake, how many really are fake |
| `fake_recall` | of all fake headlines, how many were caught |

`eval_mask_rate` = share of test words hidden. The slower the score drops, the more robust the model.

### `explanations/` (from explain.py)

| File | Question it answers |
|---|---|
| `examples.html` | **Open in a browser.** Headlines with red (fake) and blue (real) words |
| `top_words_<experiment>.png` | Which words push towards fake or real? |
| `faithfulness.png` / `.csv` | Which explanation method can we trust? |
| `stability_across_seeds.csv` | Do the 3 seeds point to the same words? |
| `method_agreement.csv` | Do the methods agree with each other? |
| `experiment_agreement.csv` | Do the experiments rely on the same words? |
| `top_words.csv` | All word scores per experiment |
| `word_scores_per_headline.csv` | Every word of every explained headline (detailed) |

---

## 7. Common problems

| Problem | Fix |
|---|---|
| `No module named 'torch'` | Run the setup step again. |
| `Missing data file: data/raw/...` | Put the 4 FakeNewsNet CSV files in `data/raw/`. |
| `No models found in models/` | Run step 1 with `--save-model models` first. |
| It's too slow | Add `--quick`, or use one seed: `--seeds 42`. |

## 8. Ideas to explore

1. Change `--mask-rate` (0.1, 0.5). Does `masked` become more robust?
2. Bigger or smaller model: `--n-layers 4` or `--d-model 64`. Does it beat the baseline?
3. In `examples.html`, find headlines the model got wrong. Which words misled it?
4. Compare the `grouped` and `random` scores. How much of "fake news detection" is really
   "fake website detection"?

## Reference

Shu, K., Mahudeswaran, D., Wang, S., Lee, D. and Liu, H. (2020) 'FakeNewsNet: A data repository
with news content, social context, and spatiotemporal information for studying fake news on social
media', *Big Data*, 8(3), pp. 171–188.
