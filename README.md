# CiteSight — Generative Information Retrieval for Science

[![GitHub](https://img.shields.io/badge/GitHub-oliverlrj%2Fcitesight-blue?logo=github)](https://github.com/oliverlrj/citesight)

A RAG-based scientific paper retrieval SaaS that generates citation-grounded answers with adversarial verification, addressing the provenance problem in AI research tools.

## Architecture

```
User Query
    │
    ▼
[Embedder] all-MiniLM-L6-v2
    │  384-dim vector
    ▼
[ChromaDB Vector Store] ──── indexed arxiv papers
    │  top-8 chunks
    ▼
[Generator] gpt-4o
    │  structured JSON: every claim anchored to exact quoted text
    ▼
[Verifier] gpt-4o-mini
    │  adversarial: SUPPORTED / PARTIAL / UNSUPPORTED per claim
    ▼
[Confidence Scorer] pure Python
    │  0.0–1.0 per claim (retrieval + lexical + quote fidelity)
    ▼
[Streamlit UI] provenance chain per claim
```

## Setup

1. Clone the repo
2. Install dependencies: `uv sync`
3. Copy `.env.example` to `.env` and add your OpenAI API key
4. Run the app: `uv run streamlit run app/streamlit_app.py`

## Usage

### Index papers

In the sidebar, enter an arXiv ID (e.g. `2005.11401`) or a topic search query.

### Ask a question

Type a research question and click **Ask CiteSight**. Each claim in the answer shows:
- **Verdict**: SUPPORTED 🟢 / PARTIAL 🟡 / UNSUPPORTED 🔴
- **Confidence score**: composite of retrieval similarity, lexical overlap, and quote fidelity
- **Source**: exact quoted text, paper title, authors, section, arXiv link

## Run the demo

```bash
uv run python demo/sample_queries.py
```

## Run tests

```bash
uv run pytest tests/ -v --ignore=tests/test_generator.py --ignore=tests/test_verifier.py --ignore=tests/test_pipeline.py
```

(API tests require OpenAI credits)

## Project structure

```
citesight/
├── ingestion/     # arxiv_fetcher.py, chunker.py
├── retrieval/     # embedder.py, vector_store.py
├── generation/    # generator.py, verifier.py
└── scoring/       # confidence.py
app/
└── streamlit_app.py
demo/
└── sample_queries.py
```
