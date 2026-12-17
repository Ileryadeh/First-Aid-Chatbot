# First Aid Chatbot

A retrieval-augmented (RAG) chatbot that answers common first aid questions. An
emergency filter checks every message first and tells the user to call 911 or
143 when it sees a red flag. Otherwise the bot retrieves the most relevant
passages from trusted first aid sources and uses a local LLM (via Ollama) to
answer only from those passages, citing them. It gives general first aid
information, not medical advice.

## Stack

- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Vector search:** FAISS `IndexFlatIP` (cosine similarity), top k = 3, similarity threshold 0.40
- **Emergency filter:** keyword rules + RapidFuzz (typos), with negation handling
- **LLM:** Ollama running locally, model `llama3.2:3b`, temperature 0
- **UI:** Streamlit

Settings live in `config.yaml`; the system prompt is `prompts/system_prompt.txt`.

## Scope

The knowledge base covers the plan's 6 first aid topics plus school procedures,
in 29 hand-written chunks (`data/chunks/chunks.yaml`). Two plan topics are split
into separate topic labels so each answer cites a clearer source:

| Plan topic | Topic labels in the chunks |
|---|---|
| Burns | `burns` |
| Cuts, scrapes and nosebleeds | `cuts_scrapes`, `nosebleeds` |
| Sprains and fractures | `sprains_fractures` |
| Falls and head injuries | `head_injuries` |
| Choking | `choking` |
| Allergic reactions and asthma attacks | `allergic_reactions`, `asthma` |
| School procedures | `school_procedures` |

**Why 29 chunks (the plan suggests about 15 to 25):** each chunk covers one
situation, so a topic is split into care steps and "when to call for help"
(for example `nosebleed-care` and `nosebleed-call-help`). Every chunk still
belongs to one of the topics above.

**Why two sources per topic:** most first aid topics combine the Virginia
Department of Health school guide with an American Red Cross page, so each
topic's steps can be cross-checked. The second source adds no content beyond
the plan's topics. Cuts and scrapes use the VDH guide only. School procedures
use the VDH guide, the Philippine Red Cross manual and one team-written chunk
(incident reporting).

Fainting, seizures, heat illness, chemical splashes and evacuation are future
work and have no chunks. Emergency wording ("a student fainted", "having a
seizure", "heat stroke") shows the 911 / 143 emergency banner. Non-emergency
wording ("feels faint", "heat exhaustion after PE") gets the guard's "ask the
school nurse" reply.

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
│   ├── retrieval_notes.md        chunk check, threshold choice, retrieval results
│   └── demo_questions.md         demo script: questions and expected behaviour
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
   uncited steps are dropped. A bare "Call emergency services immediately" step is
   replaced by the cited passage's own "call emergency services if …" signs and moved
   after the care steps. The disclaimer is shown with every non-emergency reply.

## Setup

Needs Python 3.10+ and Ollama running locally (see [Ollama setup](#ollama-setup)).

```bash
python3 -m venv .venv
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
| Route every eval question through the gates (no LLM) | `python scripts/route_eval.py` |
| Extract text from raw sources | `python -m src.ingest` (`--list`, `--source vdh\|prc\|arc`, `--topic burns`) |
| Try one question without the UI | `python -c "from src.pipeline import answer; print(answer('How do I stop a nosebleed?'))"` |
| Rebuild the chat avatar (one-off; needs Pillow) | `python scripts/make_avatar.py assets/logo.png assets/avatar.png` |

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

## Known limitations

- **No query rewriting.** The question is embedded as typed. "What can I give
  for a nosebleed?" gets the fallback reply instead of nosebleed steps, and
  typos in the main word ("nosbleed", "wrist swolen") can score under the
  threshold and fall back too.
- **Short keyword questions can fall back.** "How do I care for a sprain?"
  finds the right chunk, but its text never uses the word "sprain" (only its
  section title does, and the model sees only the text), so the model replies
  "I don't have verified information". Describing the situation works better:
  "A student twisted their ankle in PE" gets the sprain steps.
- **Listed topics only.** It covers the topics in [Scope](#scope). Other topics
  get "ask the school nurse". Future-work emergencies are the exception: "a
  student fainted" or "is having a seizure" shows the emergency banner, while
  "feels faint" gets the "ask the school nurse" reply. School questions that share words with a
  chunk can still get through the threshold. For example, "How do I report a broken
  classroom chair?" gets the student incident-reporting steps
  (see `docs/retrieval_notes.md`).
- **Not a substitute for a nurse or emergency services.** It gives general
  first aid steps from its sources, not medical advice, and it can't diagnose
  or give medicine doses. In an emergency, call 911 or 143 (PH Red Cross) and
  alert the school nurse.
- **Needs a local Ollama model.** Answers need Ollama running with
  `llama3.2:3b` pulled. Without it, the app shows the "not available right
  now" message (the emergency filter and guard still work).
- **Small local model.** `llama3.2:3b` can occasionally add a step that is
  not in its passage and still cite a real passage for it. For example, "Check
  the student's airway, breathing, and circulation (ABCs). [1]" appears in an
  answer about a bumped head, but passage [1] doesn't say it. The citation filter
  only checks that each step cites a passage that exists, so it can't catch this.
  Answers should be checked against the sources shown under each reply.
