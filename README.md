# Enterprise Hybrid RAG

Search PDFs by exact terms and meaning. Inspect the five passages supplied to the answer model and compare how keyword and vector rankings interact.

**[Interactive walkthrough](https://shanu1110.github.io/Portfolio-Shanu/demos/#rag)** · [Engineering decisions](#engineering-decisions) · [Test evidence](#test-evidence) · [![CI](https://github.com/Shanu1110/Enterprise-Hybrid-RAG-System/actions/workflows/contracts.yml/badge.svg)](https://github.com/Shanu1110/Enterprise-Hybrid-RAG-System/actions/workflows/contracts.yml)

[![Enterprise Hybrid RAG portfolio walkthrough](https://raw.githubusercontent.com/Shanu1110/Shanu1110/565ebdc1edb3c3e1246a00e0241858684d1cdcb6/previews/rag.png)](https://shanu1110.github.io/Portfolio-Shanu/demos/#rag)

## Architecture

```mermaid
flowchart TD
    A[PDF upload] --> B[Extract and split text]
    B --> C[(PostgreSQL)]
    C --> D[BM25 keyword search]
    C --> E[pgvector similarity]
    D --> F[Reciprocal rank fusion]
    E --> F
    F --> G[Top five passages]
    G --> H[Answer and sources]
```

## Engineering decisions

- **Rank fusion** combines positions instead of raw similarity scores. A passage present in both lists can outrank a stronger single match. Inspect [the implementation](app/rag_engine.py).
- **BM25** handles identifiers and exact wording. Rebuilding the index over all chunks per request is simple for a demo and expensive as the corpus grows.
- **Offline mode** uses deterministic test vectors and term matching. Set the OpenAI key before ingestion for semantic search. Use a separate database when switching embedding modes.
- **Grounding** asks the model to abstain when evidence is missing. Inspect the returned excerpts before relying on an answer. The prompt cannot guarantee factual accuracy.


## Test evidence

[GitHub Actions run](https://github.com/Shanu1110/Enterprise-Hybrid-RAG-System/actions/runs/50721336824) · **4 tests passed** on December 21, 2026. Three check ranking and input handling. The fourth checks reproducibility, scoring and the expected metrics on the labeled fixture. The run includes a downloadable JUnit report.

Run `python -m pip install -r requirements.txt pytest` followed by `python -m pytest -q -s test_rank_contract.py`.

[Four fixed ranking examples](test_rank_contract.py) produced 3/4 top hits for the dense input, 2/4 for the lexical input and 3/4 for fusion. These are hand-authored lists for testing the merge logic. They do not measure real retrieval quality.

## Reproduce the retrieval benchmark

[Benchmark source and labels](benchmark_retrieval.py) · [Regression tests](test_rank_contract.py)

Run these commands at the repository root in a clean Python environment. The reference run used Python 3.13.0, NumPy 2.2.4 and rank-bm25 0.2.2. No database, API key or downloaded model is needed.

```sh
python -m pip install -r requirements.txt numpy==2.2.4 pytest
python benchmark_retrieval.py > retrieval.json
python -m pytest -q test_rank_contract.py
python benchmark_retrieval.py --repeats 10 > retrieval_timed.json
```

| Retrieval method | Mean Recall@5 | MRR@5 |
| --- | ---: | ---: |
| Local latent semantic analysis (LSA) | 0.8889 | 0.7917 |
| BM25 | 0.8611 | **0.8472** |
| Reciprocal rank fusion | **0.9167** | 0.8352 |

These are results on **24 fictional policy passages and 18 hand-labeled queries**. Each query has one or two relevant passages. Recall measures the fraction of relevant passages found in the first five. Reciprocal rank scores the first relevant hit in those five, or zero on a miss. We average each metric equally across queries. The JSON includes each label and ranked list.

The local vector baseline projects TF-IDF counts onto 12 singular vectors learned from the passages. Both methods use lowercase whitespace tokens. Ties keep corpus order. The application fusion function combines the top ten from each method with k=60. A query with no vocabulary overlap returns no hits and counts as a miss. For example, “how much vacation can i roll over” misses the annual leave passage. Fusion found more relevant passages overall, while BM25 put the first relevant result higher on average.

This small development fixture checks ranking logic. The local LSA baseline uses only the supplied text, so these results cannot be generalized to hosted embeddings. It excludes PDF ingestion, pgvector, provider calls and answer generation. Optional p95 measures only warm in-memory ranking across all three methods. It cannot support API latency, RAGAS or faithfulness claims. For those measurements use a separate labeled corpus, record provider and database settings, and retain raw results as described in the [evaluation checklist](Enterprise_RAG_Framework_Evaluation.md).

## Quick Start with Docker Compose

The fastest way to spin up the entire stack (Database, API, and UI) is via Docker Compose:

### 1. Clone the repository
```bash
git clone https://github.com/Shanu1110/Enterprise-Hybrid-RAG-System.git
cd Enterprise-Hybrid-RAG-System
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and supply your OPENAI_API_KEY
```

### 3. Build & Run
```bash
docker compose up --build
```

- **FastAPI Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Streamlit User Interface:** [http://localhost:8501](http://localhost:8501)
- **PostgreSQL Vector DB:** `localhost:5432`

---

## 💻 Local Development Setup

If you prefer to run services locally outside Docker:

### 1. Prerequisites
- Python 3.11+
- PostgreSQL with `pgvector` installed and running

### 2. Setup Virtual Environment
```bash
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Launch Backend API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Launch Frontend UI
```bash
streamlit run frontend/ui.py --server.port=8501
```

---

## 📡 API Reference

### Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "ok"
}
```

### Ingest Document
```http
POST /upload
Content-Type: multipart/form-data
```
Uploads and parses a PDF document, chunks text with sliding overlap, generates embeddings, and indexes into pgvector and BM25.

### Query Knowledge Base
```http
POST /query
Content-Type: application/json
```
**Request Body:**
```json
{
  "query": "What are the compliance requirements for vendor onboarding?"
}
```
**Illustrative response:**
```json
{
  "answer": "Vendor onboarding requires verified tax IDs, SOC-2 certifications, and approval from the risk committee...",
  "sources": [
    "Context chunk 1 from vendor_policy_2026.pdf",
    "Context chunk 2 from compliance_manual.pdf"
  ]
}
```
