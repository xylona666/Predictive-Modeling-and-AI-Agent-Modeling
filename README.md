# Human Conversation Semantic Analysis

A Python project skeleton for dialogue-text preprocessing, semantic vector representation, similarity calculation, and result visualization.


## Research objective

Human Conversation Semantic Dynamics:

    How does semantic similarity between two individuals evolve throughout a conversation?
    We want to observe :
    (1) Has the semantic similarity between the two people changed?
    (2) Which topics or conversation stages have shown obvious changes?
    (3)Will different pre-trained models produce different analysis results?
## Project Structure

```text
human-conversation-semantic-analysis/
├── learning-notes/
│   └── machine-learning-fundamentals/
│       ├── 01_supervised_learning/
│       │   ├── README.md
│       │   ├── house_price_prediction.ipynb
│       │   └── results/
│       │
│       ├── 02_gradient_descent/
│       ├── 03_model_evaluation/
│       └── 04_classification/
├── README.md
├── requirements.txt
├── data/
│   └── sample_conversations.csv
├── notebooks/
│   ├── 01_data_preprocessing.ipynb (using Pandas、Text Cleaning)
│   ├── 02_text_embeddings.ipynb (skill:Transformer、Sentence Transformers)
│   ├── 03_semantic_similarity.ipynb (Cosine Similarity)
│   └── 04_visualization.ipynb  (Matplotlib、Seaborn)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── similarity.py
│   └── evaluation.py
|——test/
└── results/


```

Running the visualization notebook generates `similarity_plot.png` under `results/`.

## Environment Setup

Python 3.10 or later is recommended. On first use, Sentence Transformers downloads a pretrained model, so an internet connection and sufficient disk space are required.

```bash
cd ~/Predictive-Modeling-and-AI-Agent-Modeling
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m jupyterlab
```
if you use VS Code
Cmd + Shift + P → Python: Select Interpreter
choose : ~/.venv/bin/python


## Usage

Start Jupyter from the project root:

```bash
jupyter lab
```

Run the numbered notebooks in `notebooks/` in order from `01` to `04`. The `topic_id` column in the example data is a reference label for evaluating retrieval quality. For real-world data, the dataset can use only the `conversation_id,text` columns and may include `topic_id` when human annotations are available.

The project uses the multilingual Sentence Transformers model `paraphrase-multilingual-MiniLM-L12-v2` by default. You can replace it by changing `DEFAULT_MODEL_NAME` in `src/embedding.py`.

## Python API Example

```python
from src.embedding import embed_texts
from src.preprocessing import load_conversations
from src.similarity import cosine_similarity_matrix

conversations = load_conversations("data/sample_conversations.csv")
embeddings = embed_texts(conversations["text"].tolist())
similarities = cosine_similarity_matrix(embeddings)
```

---

# Human Conversation Semantic Analysis

一个用于对话文本预处理、语义向量表示、相似度计算和结果可视化的 Python 项目骨架
A Python project skeleton for preprocessing dialogue text, semantic vector representation, similarity calculation, and result visualization

## 项目结构 Structure

```text
human-conversation-semantic-analysis/
├── README.md
├── requirements.txt
├── data/
│   └── sample_conversations.csv
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_text_embeddings.ipynb
│   ├── 03_semantic_similarity.ipynb
│   └── 04_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── embedding.py
│   ├── similarity.py
│   └── evaluation.py
└── results/
```

运行可视化 Notebook 后，会在 `results/` 下生成 `similarity_plot.png`。

## 环境安装

建议使用 Python 3.10 或更高版本。首次使用时，Sentence Transformers 会下载预训练模型，需联网并预留磁盘空间。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 使用顺序

从项目根目录启动 Jupyter：

```bash
jupyter lab
```

依次运行 `notebooks/` 中编号为 `01` 至 `04` 的 Notebook。示例数据中的 `topic_id` 是用于检查检索质量的参考标签；真实数据可沿用 `conversation_id,text` 两列，并在有人工标注时提供 `topic_id`。

默认使用多语言 Sentence Transformers 模型 `paraphrase-multilingual-MiniLM-L12-v2`。可以在 `src/embedding.py` 的 `DEFAULT_MODEL_NAME` 中更换模型。

## Python API 示例

```python
from src.embedding import embed_texts
from src.preprocessing import load_conversations
from src.similarity import cosine_similarity_matrix

conversations = load_conversations("data/sample_conversations.csv")
embeddings = embed_texts(conversations["text"].tolist())
similarities = cosine_similarity_matrix(embeddings)
```
