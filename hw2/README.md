# Homework 2 · SGNS on Brown

1. [Prepare Brown, pilot and train the 18 configurations](notebooks/01_word2vec_training.ipynb)
2. [Evaluate embeddings, analyze errors and export the provisional model](notebooks/02_embedding_evaluation.ipynb)

How much do word similarity and analogy performance agree? Across the 18 models the rank correlation was 0.318. Window 5 with ten negatives gave two tied leaders by mean rank. The ID tie-break selected **w05-d050-n10** with Spearman 0.2845 on 274/353 pairs and 247/6,304 correct covered analogies (3.92%). Only 32.26% of all analogy questions were covered. All results describe one training seed.

**Provisional ranking.** The required Win353 paraphrase data and accuracy protocol were unavailable. The [public interchangeability ratings](https://github.com/kliegr/word_similarity_relatedness_datasets) do not specify this task. The two-task decision can change when the instructor's benchmark becomes available. Win353 fields are intentionally blank.

## Reproduce

Use Python 3.12 (tested on 3.12.16) and uv from this directory. The first notebook fetches and verifies the NLTK Brown archive. Gensim 4.4.0 supplies both available evaluation files. Training uses the entire lowercased corpus. All checkpoints stay local.

```bash
uv sync --locked
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked jupyter nbconvert --to notebook --execute notebooks/01_word2vec_training.ipynb --output-dir .cache --ExecutePreprocessor.timeout=14400
uv run --locked jupyter nbconvert --to notebook --execute notebooks/02_embedding_evaluation.ipynb --output-dir .cache --ExecutePreprocessor.timeout=14400
```

For interactive runs, launch `uv run --locked jupyter lab` with the same environment settings and run both notebooks in order with fresh kernels. Allow several minutes on a Core i7-6820HQ CPU (three concurrent fits, one worker each). Individual fits took 12–67 seconds. A repeat run with verified local models took about 12 seconds for notebook 1 and 44 seconds for notebook 2. Timings and serialized model hashes vary between fresh fits. Keep the model and JSON files together. For a fresh fit use an empty artifacts directory.

## Results and transfer

- [Training manifest](results/training.csv) includes checkpoint hashes, hyperparameters and elapsed seconds.
- [Search table](results/parameter_search.csv) gives fractional scores and ranks. [Category counts](results/analogy_counts.csv) reports all 14 categories and micro-aggregates.
- Transfer only `artifacts/handoff/` to the classification project's `artifacts/handoff/`. It contains `best.model`, `best.kv`, `best_model_config.json` and `best_model_metrics.json`. Use only trusted local Gensim files. The remaining 18 checkpoints support later re-evaluation.
