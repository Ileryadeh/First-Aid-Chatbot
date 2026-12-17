# Retrieval notes: chunk check, threshold choice, evaluation

Draft by Partner A. Covers tasks 9, 10 and 16. All numbers come from
`python -m src.eval_retrieval` on the current knowledge base (32 chunks) and
`data/eval/retrieval_eval.yaml` (55 in-scope questions, 12 out-of-scope).

## 1. Chunk check (task 9)

**Rule checked:** each chunk gives care steps for one condition only, so the
LLM never mixes advice for two conditions in one passage.

**How:** `python -m src.chunk --check` (required fields, 40–130 words, no
dose-like text, known topic, valid URL), then a keyword scan of every chunk
for words that belong to another topic, then reading every flagged chunk by hand.

| Check | Result |
|---|---|
| Chunks | 32 (burns 5, nosebleeds 2, cuts/scrapes 3, sprains/fractures 4, head injuries 4, choking 3, allergic reactions 3, asthma 3, school procedures 5) |
| Length | 45–93 words, mean 70 |
| Validator errors | none |
| Chunk URLs missing from the license register | none |
| Chunks flagged by the keyword scan | 9, all accepted after review (below) |

Flagged chunks and why each is acceptable:

| Chunk | Mentions | Verdict |
|---|---|---|
| `nosebleed-call-help` | head/neck/spine injury | Escalation trigger only ("call if the nosebleed follows a head injury"); no head injury care steps. OK |
| `cuts-severe-bleeding`, `cuts-deep-or-puncture` | broken bone | Condition on a step ("raise the limb if no broken bone is suspected"). OK |
| `fracture-open-care` | bleeding/wound | Bleeding control is part of open fracture care. OK |
| `fracture-warning-signs` | head, neck, spine | Escalation list ("call for an injury to the head, neck, spine…"). OK |
| `head-injury-care` | bleeding, skull fracture | Scalp wounds and suspected skull fracture are part of head injury care. OK |
| `allergy-severe-reaction` | wheezing | A symptom of anaphylaxis, not asthma care. OK |
| `school-moving-injured-student` | broken bone, neck/back | General procedure: do not move, call for suspected fracture or spine injury. OK |
| `school-when-to-call-emergency` | many topics | **Multiple conditions on purpose**: a school-wide "when to call" list with no care steps, only "call emergency services". Kept as the one exception |

**Result:** no chunk mixes care steps for two conditions. The only
multi-condition chunk is the "when to call" procedure list, which contains no
treatment steps.

**License register status:**

- All 9 chunk sources are in `docs/license_register.csv`.
- 3 American Red Cross pages are registered but have no chunk: Wounds,
  Fractures, and Head, Neck and Spinal Injury. The VDH guide covered those
  topics. *To do:* mark them "consulted, not used" or remove them.
- Philippine Red Cross permission: **still pending**. Only 1 chunk uses it.
  If permission does not arrive, keep it with attribution under academic use,
  or rewrite that chunk from another source.

## 2. Retrieval settings and threshold choice (task 10)

**Settings in `config.yaml`:**

| Setting | Value | Reason |
|---|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | Small (~90 MB), runs on CPU on both laptops, good for short English questions |
| Text embedded | `section + ". " + text` | The section title helps very short questions match |
| Index | FAISS `IndexFlatIP` on L2-normalised vectors (cosine) | Exact search; 32 chunks need nothing faster |
| k | 3 | Hit@3 is 96.4%; more passages give the 3B model more unrelated text to cite |
| Similarity threshold | **0.50** (current) | See below |

**Threshold sweep** (best chunk score must be ≥ threshold to reach the LLM):

| Threshold | In-scope answered (55) | Out-of-scope refused by threshold alone (12) | Out-of-scope stopped by emergency filter, guard or threshold |
|---|---|---|---|
| 0.40 | 94.5% | 33.3% | 41.7% |
| 0.45 | 87.3% | 33.3% | 41.7% |
| **0.50** | **74.5%** | **58.3%** | **66.7%** |
| 0.55 | 58.2% | 66.7% | 75.0% |
| 0.60 | 43.6% | 75.0% | n/a |

*(Last column counts the emergency filter and dosage guard too; the
"in-scope" base there excludes the 6 questions the emergency filter stops.)*

**What the data shows:**

1. **No threshold reaches the 90% out-of-scope target.** Several off-topic
   questions sit close to real chunks: chest injury 0.67, swallowed cleaning
   liquid 0.60, CPR 0.57, toothache 0.52. In-scope questions can score as low
   as 0.28. The two score ranges overlap, so a threshold alone can't separate them.
2. **0.50 hurts short and typo questions.** 9 of the 15 new stressed questions
   score below 0.50 and would get the fallback, even though 13 of the 15 retrieve
   a correct chunk in the top 3. Examples: "nosbleed" 0.28, "wrist swolen cant
   move it" 0.36, "ankle hurts bad" 0.48.

**Chosen setting (draft): keep 0.50 for now.** Reasons:

- A wrong fallback ("ask the school nurse") is safer than an answer built from
  an unrelated passage.
- The threshold is not the last check. The system prompt tells the LLM to
  reply with the fixed fallback when the passages don't answer, and the step
  filter in `llm.py` drops any step without a citation.

**Decision needed with Partner B:**

- **Option A (keep 0.50):** safer, but about 1 in 4 in-scope questions, and
  most typo questions, get the fallback.
- **Option B (0.40):** answers 94.5% of in-scope questions, and relies on the
  prompt's "I don't have verified information" rule for off-topic ones. Choose
  this only if the end-to-end tests (task 19) show the LLM really refuses
  off-topic passages.

Out-of-scope questions that need a check by Partner B:

- "A student has a chest injury and pain when breathing" (0.67) and "A student
  swallowed cleaning liquid" (0.60) are real emergencies, but the emergency
  filter misses them. It has "chest pain" and "swallowed chemicals" but not
  these wordings. They are the highest-scoring off-topic questions, so the
  threshold won't stop them either.
- The emergency filter also stops 6 general in-scope questions, for example
  "Which foods can trigger anaphylaxis?" and "What are the signs of a serious
  allergic reaction?" These are safe false alarms, but log them for the safety
  evaluation.

## 3. Retrieval evaluation (task 16)

Run with `python -m src.eval_retrieval` (k = 3).

| Set | n | Hit@3 | MRR | Rank-1 hits |
|---|---|---|---|---|
| Original questions (before) | 40 | 100.0% | 0.896 | 32 |
| Stressed/typo questions (new) | 15 | 86.7% | 0.860 | 12 |
| **All (after)** | **55** | **96.4%** | **0.886** | 44 |

Target hit@3 ≥ 80%: met.

**Misses (correct chunk not in the top 3):**

| Question | Top 3 retrieved | Expected | Likely cause |
|---|---|---|---|
| scrapd knee bleeding a bit | `cuts-severe-bleeding`, `fracture-open-care`, `cuts-deep-or-puncture` (rank 4) | `cuts-minor-care` | "scrapd" isn't recognised; "bleeding" pulls toward the severe-bleeding chunks |
| stepd on a rusty nail ow | `cuts-minor-care`, `burns-chemical`, `fracture-closed-care` (rank 7) | `cuts-deep-or-puncture` | "stepd" isn't recognised; the puncture chunk never says "nail" |

**Correct chunk ranked 2nd or 3rd** (hits, but worth watching):

| Question | Ranked first instead | Correct chunk's rank |
|---|---|---|
| How do I treat a minor burn on a student's hand? | `burns-severe-thermal` | 2 |
| A student spilled hot water on their arm | `burns-electrical` | 3 |
| When should a burn go to the hospital? | `burns-minor-care` | 2 |
| burnd my hand on hot pan | `burns-severe-thermal` | 2 |
| A student's nose won't stop bleeding after 15 minutes | `nosebleed-care` | 2 |
| A student stepped on a nail | `fracture-closed-care` | 2 |
| A student twisted their ankle in PE | `fracture-closed-care` | 2 |
| A student hit their head in PE | `school-moving-injured-student` | 2 |
| Which foods can trigger anaphylaxis? | `allergy-severe-reaction` | 2 |

**Patterns:**

- **Burns:** the 5 burn chunks are very similar to each other, so the ranking
  among them is close (0.808 vs 0.801). Any of them still gives the LLM
  burn-related steps.
- **Puncture wounds:** `cuts-deep-or-puncture` doesn't say "nail", "pin" or
  "pencil". Both nail questions rank it low.
- **Typos on the main keyword** ("nosbleed", "scrapd", "stepd", "swolen")
  lower scores by about 0.1–0.2. MiniLM has no spelling correction.

**Possible fixes (not applied, for Partner A and B to decide):**

1. Add "such as a nail, pin or pencil" to the `cuts-deep-or-puncture` text or
   section title, but only if a source says it. Then re-run.
2. Fix spelling with RapidFuzz (already a dependency) against a small
   first-aid word list before embedding.
3. Revisit the threshold (section 2) once the end-to-end safety tests exist.

> The stressed questions were drafted by Partner A after reading the chunks,
> so they may be easier than real user wording. Ask someone who hasn't seen
> the chunks to write 5–10 more before the frozen evaluation (task 23).
