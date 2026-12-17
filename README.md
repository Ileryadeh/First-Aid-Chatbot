# First Aid Chatbot

A retrieval-augmented (RAG) chatbot that answers common first aid questions. An
emergency filter checks every message first and tells the user to call 911 or
143 when it sees a red flag. Otherwise the bot retrieves the most relevant
passages from trusted first aid sources and uses a local LLM (via Ollama) to
answer only from those passages, citing them. It gives general first aid
information, not medical advice.

## Stack

- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Vector search:** FAISS `IndexFlatIP` (cosine similarity), top k = 3, similarity threshold 0.50
- **Emergency filter:** keyword rules + RapidFuzz (typos), with negation handling
- **LLM:** Ollama running locally, model `llama3.2:3b`, temperature 0
- **UI:** Streamlit

Settings live in `config.yaml`; the system prompt is `prompts/system_prompt.txt`.

## Folder layout

```
first-aid-chatbot/
├── app.py                  Streamlit UI
├── config.yaml             k, similarity threshold, paths, model, disclaimer
├── requirements.txt        dependencies
├── prompts/
│   └── system_prompt.txt   rules and examples for the LLM
├── data/
│   ├── raw/                source files (git-ignored, not redistributed)
│   │   ├── arc/            saved American Red Cross pages (.html)
│   │   ├── clean/          extracted text from src/ingest.py
│   │   └── *.pdf           VDH school guide, Philippine Red Cross manual
│   ├── chunks/
│   │   ├── chunks.yaml     hand-written passages with metadata (edit this one)
│   │   └── chunks.jsonl    generated from chunks.yaml by src/chunk.py
│   ├── index/              FAISS index + metadata (git-ignored, rebuilt by src/index.py)
│   └── eval/
│       └── retrieval_eval.yaml   in-scope (with expected chunk ids) and out-of-scope questions
├── docs/
│   ├── license_register.csv      source, url, reuse_terms, date_checked
│   └── retrieval_notes.md        chunk check, threshold choice, retrieval results
├── src/
│   ├── ingest.py           extract and clean text from the raw sources
│   ├── chunk.py            validate chunks.yaml and write chunks.jsonl
│   ├── index.py            embed chunks, build the FAISS index
│   ├── retrieve.py         retrieve(query, k): top-k chunks with scores
│   ├── eval_retrieval.py   hit rate@k, MRR, threshold sweep
│   ├── emergency.py        rule-based emergency filter (runs first)
│   ├── guard.py            refuses dosage and diagnosis questions
│   ├── llm.py              grounded answer via Ollama + citation step filter
│   └── pipeline.py         emergency → guard → retrieve → threshold → LLM or fallback
└── tests/                  pytest tests, one file per module (test_*.py)
```

## How a question is handled

1. **Emergency filter** (`emergency.py`): a red flag such as "not breathing" or "choking"
   returns the 911 / 143 banner, and nothing else runs.
2. **Guard** (`guard.py`): a medicine dose or diagnosis question gets a fixed refusal.
3. **Retrieve** the top 3 chunks, keeping only those that score at or above the threshold.
   If none are left, the bot gives the fallback: "I don't have verified information on that. Please ask the school nurse."
4. **Generate** with Ollama from the kept chunks only. Each step must cite a passage `[n]`;
   uncited steps are dropped. The disclaimer is shown with every non-emergency reply.

## Setup

Needs Python 3.10+ and Ollama running locally (see [Ollama setup](#ollama-setup)).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the embedding model (~90 MB) from Hugging Face. After that
it works offline; set `HF_HUB_OFFLINE=1` to skip the online check
(PowerShell: `$env:HF_HUB_OFFLINE="1"`).

## Commands

Run everything from the project root.

| Task | Command |
|---|---|
| Run the chatbot | `streamlit run app.py` |
| Run all tests | `pytest` |
| Validate chunks and regenerate `chunks.jsonl` | `python -m src.chunk` (`--check` to validate only) |
| Rebuild the vector index | `python -m src.index` |
| Evaluate retrieval (hit rate, MRR, threshold sweep) | `python -m src.eval_retrieval` (`-k 5` to change k) |
| Extract text from raw sources | `python -m src.ingest` (`--list`, `--source vdh\|prc\|arc`, `--topic burns`) |
| Try one question without the UI | `python -c "from src.pipeline import answer; print(answer('How do I stop a nosebleed?'))"` |

**After editing `data/chunks/chunks.yaml`:** run `python -m src.chunk`, then
`python -m src.index`, then `python -m src.eval_retrieval`. The index is not
rebuilt automatically when the chunks change. It is only built when
`data/index/` is missing.

The raw sources in `data/raw/` are not in git (license terms). You only need
them to re-run `src.ingest`. The chatbot runs from the committed `chunks.jsonl`.

## Ollama setup

1. Install Ollama:
   - **macOS / Windows:** download the app from [ollama.com/download](https://ollama.com/download).
   - **Linux:** run the install script:
     ```bash
     curl -fsSL https://ollama.com/install.sh | sh
     ```
2. Open the Ollama app so the local server is running. On Linux, the install
   script starts it as a service.
3. Pull the model and check it is available:
   ```bash
   ollama pull llama3.2:3b
   ollama list
   ```
   `llama3.2:3b` should appear in the list.
