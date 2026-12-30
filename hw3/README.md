# Homework 3 · Representation choice for restaurant reviews

1. [Audit the data, reproduce the original demo and fit training-only counts](notebooks/01_baseline_classification.ipynb)
2. [Validate the handoff and compare frozen review representations](notebooks/02_embedding_classification.ipynb)

Does averaging word embeddings help a logistic classifier? Google News Word2Vec delivered the best positive F1 on the fixed 200-review test set. All controlled runs train on the same 800 reviews. Each partition is balanced. Positive means Liked = 1.

| Controlled features | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Bag of words | 0.750 | 0.7660 | 0.720 | 0.7423 |
| Brown Word2Vec (provisional) | 0.630 | 0.6413 | 0.590 | 0.6146 |
| Google News Word2Vec | 0.835 | 0.8941 | 0.760 | 0.8216 |
| GloVe | 0.705 | 0.7303 | 0.650 | 0.6878 |

The [original three classifiers](results/upstream.csv) use a separate seeded run of the [upstream demo](https://github.com/gramai/Review-Classification/tree/f775225e50fd5ef771083bcb021e9fd6a57f0a63) by Grama Ioan-Emanuel (MIT). Its logistic regression scored 78% accuracy. That demo learns the vocabulary before splitting, and one normalized review occurs in both partitions. The controlled experiment groups duplicates and learns counts on training rows only. The first notebook explains the compatibility changes and scoring checks.

## Reproduce independently

Use Python 3.12 (tested on 3.12.16), Git and uv. Run from this directory. Keep a clean checkout of the upstream repository beside the parent project. On a fresh machine run the clone command once.

```bash
git clone https://github.com/gramai/Review-Classification.git ../../Review-Classification
git -C ../../Review-Classification checkout --detach f775225e50fd5ef771083bcb021e9fd6a57f0a63
uv sync --locked
```

Place the trusted **w05-d050-n10** bundle in `artifacts/handoff/` with `best.model`, `best.kv`, `best_model_config.json` and `best_model_metrics.json`. With the two projects side by side the one-time transfer is

```bash
mkdir -p artifacts/handoff
cp ../hw2/artifacts/handoff/best* artifacts/handoff/
```

This is the **provisional** model selected from 18 Brown configurations using WordSim353 and Google analogies. The Win353 paraphrase corpus and scoring protocol are pending. Classification only loads and validates the transferred weights. An instructor-supplied protocol could change the selection.

```bash
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked jupyter nbconvert --to notebook --execute notebooks/01_baseline_classification.ipynb --output-dir .cache --ExecutePreprocessor.timeout=14400
uv run --locked jupyter nbconvert --to notebook --execute notebooks/02_embedding_classification.ipynb --output-dir .cache --ExecutePreprocessor.timeout=14400
```

For interactive use run `uv run --locked jupyter lab` with the same settings, select this project's kernel and run each notebook from a fresh kernel in order. With inputs cached the two runs took about 11–17 seconds each on a Core i7-6820HQ CPU.

The first run fetches NLTK stop words and streams the first 100,000 entries of each [Gensim release](https://github.com/piskvorky/gensim-data/blob/master/list.json), verifying the retained records by SHA-256. The notebooks document source terms and casing. Local inputs, predictions and split indices stay out of version control. The vocabulary limit, differences in training data and vector size, mean pooling and a single split constrain generalization.

[Controlled scores](results/comparison.csv) · [Class metrics](results/per_class.csv) · [Vocabulary and token coverage](results/coverage.csv)
