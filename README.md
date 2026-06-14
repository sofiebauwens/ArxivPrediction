# arXiv Category Prediction

Predicting the primary subject category of arXiv papers from their text, built for
the university course *Advanced Analytics*.

## What it does

- Loads arXiv article metadata from nested JSON folders into a DataFrame.
- Derives the top-level category (e.g. `cs`, `math`, `stat`) as the target.
- Builds sentence embeddings with **Sentence-Transformers**, then trains a
  classifier at scale using **Spark MLlib**.

## Files

| File | Description |
|---|---|
| `assignment-3-final.ipynb` | End-to-end notebook: data loading, embeddings, Spark MLlib training & evaluation |

## Running it

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install pandas numpy scikit-learn sentence-transformers torch pyspark transformers tqdm jupyter
jupyter notebook assignment-3-final.ipynb
```

> Originally run on Kaggle with GPU. The arXiv dataset is not included — point the
> `base_path` in the first cell at your local copy.

## Stack

Sentence-Transformers · PyTorch · Spark MLlib (PySpark) · pandas
