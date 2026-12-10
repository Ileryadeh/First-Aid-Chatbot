# First Aid Chatbot

A retrieval-augmented (RAG) chatbot that answers common first aid questions. An
emergency filter checks every message first and tells the user to call 911 or
143 when it sees a red flag. Otherwise the bot retrieves the most relevant
passages from trusted first aid sources and uses a local LLM (via Ollama) to
answer only from those passages, citing them. It gives general first aid
information, not medical advice.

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
    └── test_smoke.py   checks every module imports
```

## Setup

Needs Python 3.10+ and [Ollama](https://ollama.com) running locally.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app.py
```
