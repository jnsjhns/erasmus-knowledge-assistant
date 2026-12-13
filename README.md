# Erasmus Knowledge Assistant

A retrieval-based knowledge assistant for prospective exchange students at ISEP Paris. The project organizes synthetic student interviews and official information into a searchable knowledge base.

Developed as part of the WFP2 course at FH Campus Wien.

## Current Features

- Structured interview data built from 15 synthetic transcripts
- BM25 keyword search across interview answers and official information
- Semantic search using multilingual sentence embeddings
- BM25 returns up to 20 positive-scoring results by default
- Evaluation on 15 test queries using a graded, manually reviewed Reference Standard
- Precision@10, Recall@10, MRR@10, and nDCG@10 metrics

LLM-based answer generation is not implemented yet.

## Data

All people, interviews, and experiences in this project are synthetic. They do not describe real ISEP students.

- `data/raw/interviews/` — source interview transcripts (`P01.txt` to `P15.txt`)
- `data/raw/personas/` — source persona descriptions
- `data/raw/questions/` — interview guide source
- `data/processed/interviews.json` — structured answers linked to interviews and questions
- `data/processed/personas.json` — structured persona metadata
- `data/processed/questions.json` — structured interview guide
- `data/processed/official_info.json` — official information used by search
- `scripts/search_data.py` — shared document and evaluation-query loading for BM25 and semantic search
- `data/evaluation/test_queries.json` — evaluation queries and information needs
- `data/evaluation/reference_standard/` — relevance judgments for each query (`Q01.json` to `Q15.json`), exported from the manual-review workbook
- Each query file reports the number of judged documents (scores 1–5) and relevant documents (scores 3–5); results contain document IDs and relevance scores, not ranks
- `data/evaluation/relevance_score.json` — relevance scale and threshold definitions

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Git Bash on Windows
source .venv/Scripts/activate

# macOS or Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
```

## Build and Check the Dataset

Build the structured interview dataset from the raw transcripts, then validate it:

```bash
python scripts/build_interviews.py
python scripts/check_interviews.py
```

## BM25 Search

Run a single question. The default is up to 20 positive-scoring results; `--top-k` can override the limit.

```bash
python scripts/bm25_search.py "Wie viel kostet das Wohnen und Leben in Paris für Austauschstudierende?" --json
```

Save the results to a JSON file:

```bash
python scripts/bm25_search.py "Wie viel kostet das Wohnen und Leben in Paris für Austauschstudierende?" --top-k 20 --output results/wohnung_kosten.json
```

Generate BM25 results for all evaluation queries:

```bash
python scripts/generate_bm25_results.py
```

This writes results to `results/chunk100_overlap20/bm25/` by default. Change the shared chunk settings with `--chunk-size` and `--overlap`; use `--chunk-size 0 --overlap 0` for unchunked documents. BM25 uses each query's full `information_need` question and NLTK's standard German stopword list on questions and chunks; no source boost is applied.

## Semantic Search

Run a single full-text search:

```bash
python scripts/semantic_search.py "Wie viel kostet das Wohnen und Leben in Paris für Austauschstudierende?" --json
```

Generate semantic results for all evaluation questions using the same chunks:

```bash
python scripts/generate_semantic_results.py
```

Both generators use the same chunk size, overlap, and run directory. For example, run each with `--chunk-size 80 --overlap 20 --run-id chunks80` to compare them without overwriting another configuration. Chunk hits are grouped by their original document ID before evaluation.

Inspect what a document's chunks contain and what the model actually receives after its token limit:

```bash
python scripts/inspect_chunks.py p02_q3 --chunk-size 0 --overlap 0
```

Use the default chunk settings by leaving out those options, or provide another `--chunk-size` and `--overlap`. The script reports both the chunk text and the text retained for embedding.

Compare the embeddings of two text chunks with the same model used by semantic search:

```bash
python scripts/compare_embeddings.py "Erster Chunk" "Zweiter Chunk"
```

The script reports cosine similarity. Add `--show-vectors` to print both full embedding vectors, or omit both text arguments to enter the chunks when prompted.

## Evaluation

The relevance judgments use scores from 0 to 5. Scores of 3 or higher count as relevant for Precision, Recall, and MRR. nDCG uses the graded scores.

Evaluate BM25 results:

```bash
python scripts/calculate_metrics.py --retriever bm25 --run-id chunk100_overlap20
```

Evaluate semantic-search results with the same Reference Standard:

```bash
python scripts/calculate_metrics.py --retriever semantic --run-id chunk100_overlap20
```

The metric script reads the Top-20 files for the selected retriever and evaluates their first 10 results. Versioned results can be evaluated with the same run ID used by both generators:

```bash
python scripts/calculate_metrics.py --retriever bm25 --run-id chunks80
python scripts/calculate_metrics.py --retriever semantic --run-id chunks80
```

Versioned results and metrics are saved under `results/<run-id>/`.

Queries with no relevant Reference Standard judgments have undefined Recall. Their per-query Recall is stored as `null` and excluded from the mean Recall.

## Project Structure

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│       ├── reference_standard/
│       ├── relevance_score.json
│       └── test_queries.json
│
├── results/
│   └── <run-id>/
│       ├── bm25/
│       ├── semantic/
│       └── metrics/
│
└── scripts/
    ├── chunking.py
    ├── bm25_search.py
    ├── build_interviews.py
    ├── calculate_metrics.py
    ├── check_interviews.py
    ├── generate_bm25_results.py
    ├── generate_semantic_results.py
    ├── search_data.py
    └── semantic_search.py
```

