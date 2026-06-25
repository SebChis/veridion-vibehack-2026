# AI-Powered B2B Intent Qualification Engine

> **Note:** This repository is a refactored, modularized, and production-ready version of a prototype originally built during a 2026 hackathon in collaboration with my team. This specific repository showcases my work in re-architecting the codebase to adhere to strict Object-Oriented Programming (OOP) principles, ensuring scalability, clean separation of concerns, and an enhanced interactive UI.

An advanced hybrid search engine designed to accurately match natural language queries against a database of B2B companies. The system qualifies user intents by combining deep semantic understanding with strict hard-filtering mechanisms.

##  Architecture Overview

The codebase is strictly modularized to separate data processing, business logic, machine learning models, and the presentation layer.

### `app.py` — Presentation Layer

- Lightweight Streamlit frontend
- Handles user inputs and renders the interactive UI
- Fully decoupled from the underlying search logic

### `search_engine.py` — Retrieval & ML Models

Encapsulates the core search intelligence using Object-Oriented Programming principles.

Includes:

- `BM25Search` — sparse/lexical retrieval
- `CompressedSemanticSearch` — dense vector search using FAISS and `all-MiniLM-L6-v2`
- `CrossEncoderReranker` — deep relevance scoring using `ms-marco-MiniLM-L-6-v2`

### `filtering.py` — Rule-Based NLP & Data Structures

Contains:

- `StructuredFilter` for extracting and enforcing structured constraints
- Custom `SegmentTree` implementation for efficient numeric range filtering

Supports filters such as:

- Employee count
- Revenue ranges
- Geographic constraints
- Exact-match business requirements

### `data_processing.py` — Data Pipeline

Responsible for:

- Data cleaning
- Parsing
- Deduplication
- Dataset preparation

##  Key Features

### Hybrid Retrieval

Combines:

- Lexical search (BM25)
- Semantic vector search (FAISS)

Results are merged using **Reciprocal Rank Fusion (RRF)** to maximize recall.

### Natural Language Intent Parsing

Extracts structured constraints directly from free-text queries.

Examples:

- "Companies with more than 100 employees"
- "SaaS companies in Romania"
- "Healthcare startups under 50 employees"

### Cross-Encoder Re-ranking

Re-evaluates top candidates from the retrieval stage and assigns precise relevance scores for higher-quality results.

### Interactive UI

Fast and responsive web interface built with Streamlit.

## ⚙️ Installation & Usage

Follow these steps to run the engine locally.

### 1. Clone the Repository

```bash
git clone https://github.com/SebChis/veridion-vibehack-2026.git
cd veridion-vibehack-2026
```

### 2. Set Up a Virtual Environment

Using a virtual environment is strongly recommended.

```bash
# Create the virtual environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place the `companies.txt` dataset (JSON Lines format) in the root directory of the project.

### 5. Run the Application

```bash
streamlit run app.py
```

> **Note:** The first launch may take several minutes because the NLP models, tokenizers, and retrieval indexes need to be downloaded and initialized.

##  Search Pipeline

```text
User Query
     │
     ▼
Intent Parsing & Structured Filters
     │
     ▼
BM25 Retrieval
     │
     ├─────────┐
     ▼         │
FAISS Search   │
     │         │
     └────┬────┘
          ▼
Reciprocal Rank Fusion (RRF)
          │
          ▼
Cross-Encoder Re-ranking
          │
          ▼
Filtered & Ranked Results
```

##  Technologies Used

### Programming Language

- Python 3

### Machine Learning & NLP

- sentence-transformers
- faiss-cpu
- rank-bm25
- scikit-learn
- nltk

### Data Processing

- pandas
- numpy

### Frontend

- streamlit

##  Learning Outcomes

This project demonstrates:

- Object-Oriented Software Architecture
- Information Retrieval Systems
- Semantic Search with Embeddings
- Dense and Sparse Retrieval Fusion
- Natural Language Query Understanding
- Rule-Based NLP Filtering
- Ranking and Re-ranking Pipelines
- Interactive ML Application Development
