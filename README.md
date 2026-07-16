# PARS — Personalised Agnostic Recommender System

PARS is a domain-agnostic recommendation architecture 
instantiated for Amanda, a personalised online 
fruit and vegetable shop. It combines semantic 
retrieval, adaptive scoring, and nutritional 
gap-filling into a three-stage pipeline, and is 
compared against three baselines: Content-Based 
filtering, Collaborative Filtering, and an 
LLM-based recommender.

---

## Project Structure

```
recommendation_system/
├── Phase1/                  # Offline data preparation
│   ├── build/               # Pipeline scripts (run once)
│   ├── cleaners/            # Data cleaning
│   ├── encoders/            # Product and user encoders
│   ├── constraints/         # Constraint filter + expander
│   └── pairings/            # Flavour pairing builder
├── Phase2/                  # PARS three-stage pipeline
│   ├── build/               # FAISS index builder
│   ├── retrieval/           # Stage 1: dual FAISS search
│   ├── scoring/             # Stage 2: adaptive scoring
│   └── reranking/           # Stage 3: reranking + reasons
├── baselines/               # CB, CF, LLM baselines
├── frontend/                # Flask web interface
│   ├── app.py               # API server
│   └── index.html           # A/B testing interface
└── data/
    ├── raw/                    # Source Excel files
    ├── clean/                  # Cleaned DataFrames
    └── processed/              # Cached embeddings + indices
```

---

## Requirements

- Python 3.10+
- An OpenAI API key (required for Phase 1 enrichment and the LLM baseline only)

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file at the repo root:

```
OPENAI_API_KEY=your_key_here
```

---

## Build (run once, in order)

These steps prepare the data and build the search 
indices. Outputs are cached to disk and never 
recomputed at inference time.

```bash
# Step 1 — Clean raw data
python Phase1/build/01_clean.py

# Step 2 — Precompute goal weights cache
python baselines/goal_weights_cache.py

# Step 3 — Enrich products with LLM summaries
# Requires OPENAI_API_KEY
python Phase1/build/02_enrich.py

# Step 4 — Expand user constraints with LLM
# Requires OPENAI_API_KEY  
python Phase1/build/03_expand.py

# Step 5 — Build flavour pairing matrix
# Requires OPENAI_API_KEY
python Phase1/build/04_pairings.py

# Step 6 — Build FAISS indices
python Phase2/build/01_build_index.py

# Step 7 — Precompute caches and start server
python frontend/app.py --recompute
```

---

## Run

```bash
# Default — no explanation strings shown
python frontend/app.py

# With explanation strings
python frontend/app.py --explanations
```

Opens at [http://localhost:5000](http://localhost:5000)

**Note:** The startup might take around a minute.

The interface allows side-by-side A/B comparison 
of all four recommendation methods, with live 
metrics (diversity, novelty, nutritional range, 
latency) and a basket panel with nutritional 
coverage tracking.

---

## Data

Raw data files are not committed to this repository 
due to size. The `data/raw/` folder expects:

- `amanda_catalogue_correct_subset.xlsx` — 534 products
- `amanda_user_profiles_expanded.xlsx` — 32 users
- `amanda_purchase_history_expanded.xlsx` — purchase history

---

## Author

Dominika Chojnacka, Paris-Saclay University, BleuAI 
