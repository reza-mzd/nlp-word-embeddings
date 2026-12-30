# Word embeddings and restaurant review classification

| Study | Executed notebooks | Setup and results |
|---|---|---|
| Homework 2 | [Train 18 SGNS models](hw2/notebooks/01_word2vec_training.ipynb) · [Evaluate and select](hw2/notebooks/02_embedding_evaluation.ipynb) | [Brown and benchmark protocol](hw2/README.md) |
| Homework 3 | [Reproduce the baseline](hw3/notebooks/01_baseline_classification.ipynb) · [Compare four representations](hw3/notebooks/02_embedding_classification.ipynb) | [Review data and transfer steps](hw3/README.md) |

Do embeddings that score well on similarity and analogies also improve sentiment classification? The provisional Brown model achieved positive F1 of 0.615 on the held-out reviews. Training-only counts reached 0.742 and Google News Word2Vec led at 0.822.

Both projects use separate locked uv environments tested on Python 3.12.16. Run the notebooks in table order from their respective project folders. The first project downloads Brown and uses Gensim evaluation data. The second requires only the exported model bundle, a pinned review repository and the public inputs listed in its guide. Local training took several minutes on a Core i7-6820HQ CPU. Cached classification took under a minute.

**Evaluation status.** The Win353 paraphrase corpus and accuracy protocol were unavailable. The Brown checkpoint uses a provisional two-task ranking. Classification uses a single grouped split and the first 100,000 entries of each pretrained source.
