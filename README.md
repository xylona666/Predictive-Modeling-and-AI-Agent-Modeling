# Conversation Semantic Analysis

[![tests](https://github.com/xylona666/Predictive-Modeling-and-AI-Agent-Modeling/actions/workflows/tests.yml/badge.svg)](https://github.com/xylona666/Predictive-Modeling-and-AI-Agent-Modeling/actions/workflows/tests.yml)

Embeds conversation messages with pre-trained sentence-transformer models and measures how close in meaning they are, as a base for studying how two speakers converge or drift apart during a conversation.

**Status:** the pipeline currently computes a static pairwise similarity matrix and topic-retrieval metrics. Tracking similarity *between speakers over time* needs speaker and turn columns in the data and is the next step.

## Research questions (where this is heading)
1. Does the semantic similarity between two speakers change as a conversation goes on?
2. At which topics or stages does it change the most?
3. Do different pre-trained embedding models lead to different conclusions?

## Pipeline
```
CSV of messages ──► clean text ──► sentence embeddings ──► cosine-similarity matrix ──► Recall@k / MAP@k + plots
  preprocessing.py                 embedding.py            similarity.py                 evaluation.py   notebooks/04
```
- **Embeddings** — Sentence Transformers, `paraphrase-multilingual-MiniLM-L12-v2` by default (multilingual; change `DEFAULT_MODEL_NAME` in `src/embedding.py` to compare models).
- **Evaluation** — when messages carry a human `topic_id`, each message is used as a query and the ranking of the others is scored with Recall@k and MAP@k (self-matches excluded).
- **Tests** — unit tests for cleaning, similarity and the ranking metrics run on every push (GitHub Actions).

## Project layout
```
data/sample_conversations.csv    example input: conversation_id, text, topic_id (optional)
src/                             reusable code (preprocessing, embedding, similarity, evaluation)
notebooks/01–04                  step-by-step analysis, run in order
tests/                           pytest suite
learning-notes/                  ML fundamentals practice (supervised learning, house prices)
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
jupyter lab                      # run notebooks/01 → 04
pytest -q
```
The first run downloads the embedding model, so it needs internet access.

```python
from src.preprocessing import load_conversations
from src.embedding import embed_texts
from src.similarity import cosine_similarity_matrix
from src.evaluation import ranking_metrics

df = load_conversations("data/sample_conversations.csv")
sims = cosine_similarity_matrix(embed_texts(df["text"].tolist()))
if "topic_id" in df:  # labels are optional; metrics need them
    print(ranking_metrics(sims, df["topic_id"].tolist(), k=3))
```

## Tech stack
Python · pandas · NumPy · Sentence Transformers / PyTorch · scikit-learn · Matplotlib / Seaborn · pytest · GitHub Actions
