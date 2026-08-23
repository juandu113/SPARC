# SPARC

PyTorch implementation of **Transfer Structure, Not Item Identity: Structural Pattern Migration for Archive-Enhanced Multi-behavior Recommendation (2026)**.

The archive contains the single-file training/evaluation script and a data
format checker. It does **not** redistribute any interactions. Tmall,
Beibei, Taobao, JData, and RetailRocket are public multi-behavior datasets
and must be downloaded separately.

## Repository layout

```text
SPARC/
|-- SPARC.py
|-- requirements.txt
|-- data/
|   `-- README.md
|-- tools/
|   `-- verify_data.py
`-- checkpoints/
```

## Environment

- Python 3.10 or later
- PyTorch 2.0 or later
- CUDA-capable GPU recommended

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

`faiss` is optional. When installed, structural-neighbor retrieval uses a
HNSW index; otherwise the code automatically falls back to blocked exact
top-k search.

## Data format

Place each dataset under `data/<dataset>/interactions.txt` with one
interaction per line, tab-separated, no header:

```text
<user_id>\t<item_id>\t<behavior>\t<timestamp>
```

- IDs are arbitrary strings (they are re-indexed internally from 0).
- Behavior names are arbitrary strings (e.g. `click`, `cart`, `fav`,
  `buy`); `--target` selects the behavior to optimize and evaluate.
- Timestamps must be non-decreasing within each user's sequence.

Check any prepared copy with:

```bash
python tools/verify_data.py data/tmall/interactions.txt --target buy
```

## Train / evaluate

```bash
python SPARC.py --dataset tmall --target buy
python SPARC.py --dataset beibei --target buy
python SPARC.py --dataset retailrocket --target purchase
```

Evaluation is full-ranking: for every user, the model ranks the entire
item catalog with all training interactions masked, and reports per-user
mean Recall@10 / NDCG@10 / HitRate@10 on the held-out target-behavior
block (last 10% for test, previous 10% for validation).
