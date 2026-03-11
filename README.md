# SEC EDGAR Financial Intelligence — RAG Pipeline

A 2-agent RAG system built on **Google ADK + Gemini** that lets users query SEC financial filings (10-K, 10-Q) for Apple, Microsoft, Google, Amazon, and Nvidia in plain English.

## Architecture

```
User Query
    ↓
[Agent 1: Retrieval Agent]  ──► ChromaDB (Vector Store)
    ↓ top-5 chunks + metadata
[Agent 2: Synthesis Agent]  ──► Gemini 1.5 Pro
    ↓
Answer + Citations + Confidence Score
    ↓
Observability Log (traces.jsonl)
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
```bash
cp .env.example .env
# Add your GOOGLE_API_KEY to .env
```

### 3. Ingest SEC filings (one-time)
```bash
python main.py --ingest
```

### 4. Run the demo UI
```bash
streamlit run app.py
```

### 5. CLI queries
```bash
python main.py --query "What are Apple's primary risk factors?"
python main.py --query "How does Nvidia compete in AI?" --ticker NVDA
```

### 6. Run RAGAS evaluation
```bash
python main.py --eval
```

## Data Coverage

| Company | Ticker | Filings |
|---|---|---|
| Apple Inc. | AAPL | 10-K + 10-Q |
| Microsoft Corporation | MSFT | 10-K + 10-Q |
| Alphabet Inc. | GOOGL | 10-K + 10-Q |
| Amazon.com Inc. | AMZN | 10-K + 10-Q |
| NVIDIA Corporation | NVDA | 10-K + 10-Q |

**~1,500 chunks | ~12MB vector store | ~2–4s query latency**

## Evaluation Metrics (RAGAS)

| Metric | Target |
|---|---|
| Faithfulness | ≥ 0.85 |
| Answer Relevancy | ≥ 0.85 |
| Context Precision | ≥ 0.80 |
| Context Recall | ≥ 0.80 |
