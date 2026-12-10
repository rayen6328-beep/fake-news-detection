# Fake News Detection with an Explainable Transformer

Project for B198 End-to-End Data Science Project (Gisma University of Applied Sciences), topic "Detecting and Mitigating Fake News".

I train a small transformer to classify news headlines as fake or real and then look at which words the model uses. I also test if the model still works when the test data comes from different websites or a different type of news.

## Dataset

FakeNewsNet (Shu et al., 2020): https://github.com/KaiDMML/FakeNewsNet

The 4 csv files are in `data/raw/` (politifact = politics, gossipcop = celebrity news). I only use the `title` column. After removing empty and duplicate titles:

| | headlines | fake | websites |
|---|---|---|---|
| gossipcop | 20615 | 23% | 2342 |
| politifact | 981 | 43% | 459 |

The data is unbalanced, so I use macro-F1 as the main metric.

## How to run

```
pip install -r requirements.txt
python src/transformer.py --experiments random grouped masked cross --seeds 42 43 44 --save-model models
python src/explain.py --transformer-dir models
```

Training takes around 30-40 min on CPU (`--quick` for a short test run).

To check your own headline (a trained model is already in `models/`):

```
python src/predict.py "BREAKING: celebrity couple secretly split"
```

## Experiments

- **random**: normal stratified split (65/15/20)
- **grouped**: split by website, so the test set only has websites the model never saw
- **masked**: 25% of the words are replaced by [MASK] during training
- **cross**: train on gossipcop and test on politifact, and the other way around

Every experiment is run with seeds 42, 43, 44. I also train TF-IDF + logistic regression on the same splits as a baseline.

## Results

Macro-F1, mean ± std over 3 seeds:

| | transformer | tf-idf baseline |
|---|---|---|
| random | 0.716 ± 0.009 | 0.769 ± 0.005 |
| grouped | 0.704 ± 0.023 | 0.768 ± 0.027 |
| masked | 0.709 ± 0.014 | 0.769 ± 0.005 |
| gossipcop → politifact | 0.549 ± 0.022 | 0.552 ± 0.010 |
| politifact → gossipcop | 0.404 ± 0.050 | 0.432 ± 0.010 |

- The baseline is better than the transformer. Headlines are short and the dataset is not very big.
- Grouped is only slightly lower than random, so the model is not just learning the websites.
- With 50% of the test words masked, the masked model gets 0.638 vs 0.571 for random, so the masking helps.
- Cross-domain is close to guessing, so a model trained on one type of news doesn't transfer.

For the explanations, integrated gradients and occlusion were more faithful than attention (removing their top 5 words drops the confidence by ~0.36, attention ~0.18-0.21, random words 0.13). A lot of the top "fake" words are celebrity names (brad, angelina, gwen), so the model partly learns who the news is about.

## Files

```
data/raw/            dataset
src/transformer.py   training + baseline
src/explain.py       word importance, faithfulness, examples.html
src/predict.py       test a single headline
results/             scores
explanations/        plots, tables and examples.html
```

## References

Shu, K., Mahudeswaran, D., Wang, S., Lee, D. and Liu, H. (2020) 'FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media', *Big Data*, 8(3), pp. 171-188.

Abnar, S. and Zuidema, W. (2020) 'Quantifying attention flow in transformers', *Proceedings of ACL 2020*, pp. 4190-4197.

Sundararajan, M., Taly, A. and Yan, Q. (2017) 'Axiomatic attribution for deep networks', *Proceedings of ICML 2017*, pp. 3319-3328.
