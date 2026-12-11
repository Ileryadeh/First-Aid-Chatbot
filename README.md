# First Aid Chatbot

A retrieval-augmented (RAG) chatbot that answers common first aid questions. An
emergency filter checks every message first and tells the user to call 911 or
143 when it sees a red flag. Otherwise the bot retrieves the most relevant
passages from trusted first aid sources and uses a local LLM (via Ollama) to
answer only from those passages, citing them. It gives general first aid
information, not medical advice.

## Stack

- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Vector search:** FAISS, or a plain NumPy array, which is enough for the small knowledge base
- **LLM:** Ollama running locally, model `llama3.2:3b`, temperature 0
- **UI:** Streamlit

## Folder layout

```
first-aid-chatbot/
├── app.py              Streamlit UI
├── requirements.txt    dependencies
├── data/
│   ├── raw/            source documents (not committed)
│   ├── chunks/         passages with source metadata
│   └── eval/           evaluation questions
├── docs/
│   └── license_register.csv   source, url, reuse_terms, date_checked
├── src/
│   ├── ingest.py       load source documents
│   ├── chunk.py        split documents into passages
│   ├── index.py        embed passages, build the FAISS index
│   ├── retrieve.py     top-k passage retrieval
│   ├── emergency.py    rule-based emergency filter
│   ├── llm.py          grounded answers via Ollama
│   └── pipeline.py     emergency filter → retrieve → answer or fallback
└── tests/
    ├── conftest.py     puts the project root on sys.path for pytest
    └── test_smoke.py   checks every module imports
```

## Setup

Needs Python 3.10+ and Ollama running locally (see [Ollama setup](#ollama-setup)).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app.py
```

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
