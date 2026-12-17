# Retrieval notes: chunk check, threshold choice, evaluation

Covers tasks 9, 10 and 16. All numbers come from `python -m src.eval_retrieval`
and `python scripts/route_eval.py` on the current knowledge base (29 chunks)
and `data/eval/retrieval_eval.yaml` (52 in-scope questions, 30 out-of-scope),
with similarity threshold 0.40.

## Scope

The knowledge base covers the plan's 6 first aid topics plus school
procedures, in 29 chunks. Two plan topics are split into separate topic labels
so each answer cites a clearer source:

| Plan topic | Topic labels | Chunks |
|---|---|---|
| Burns | `burns` | 3 |
| Cuts, scrapes and nosebleeds | `cuts_scrapes`, `nosebleeds` | 3 + 2 |
| Sprains and fractures | `sprains_fractures` | 4 |
| Falls and head injuries | `head_injuries` | 4 |
| Choking | `choking` | 3 |
| Allergic reactions and asthma attacks | `allergic_reactions`, `asthma` | 3 + 3 |
| School procedures | `school_procedures` | 4 |

Fainting, seizures, heat illness, chemical splashes and evacuation are future
work and have no chunks. Emergency wording ("a student fainted", "having a
seizure", "heat stroke") shows the emergency banner (`src/emergency.py`).
Non-emergency wording ("feels faint", "heat exhaustion after PE") is refused
by the guard as an "uncovered" topic (`src/guard.py`) with "ask the school nurse".

## 1. Chunk check (task 9)

**Rule checked:** each chunk gives care steps for one condition only, so the
LLM never mixes advice for two conditions in one passage.

**How:** `python -m src.chunk --check` (required fields, 40–130 words, no
dose-like text, known topic, valid URL), then a keyword scan of every chunk
for words that belong to another topic, then reading every flagged chunk by hand.

| Check | Result |
|---|---|
| Chunks | 29 (burns 3, nosebleeds 2, cuts/scrapes 3, sprains/fractures 4, head injuries 4, choking 3, allergic reactions 3, asthma 3, school procedures 4) |
| Length | 45–128 words, mean 72 |
| Validator errors | none |
| Chunks flagged by the keyword scan | 8, all accepted after review (below): the 9 flagged in the 32-chunk draft, minus the merged `school-moving-injured-student` |

Flagged chunks and why each is acceptable:

| Chunk | Mentions | Verdict |
|---|---|---|
| `nosebleed-call-help` | head/neck/spine injury | Escalation trigger only ("call if the nosebleed follows a head injury"); no head injury care steps. OK |
| `cuts-severe-bleeding`, `cuts-deep-or-puncture` | broken bone | Condition on a step ("raise the limb if no broken bone is suspected"). OK |
| `fracture-open-care` | bleeding/wound | Bleeding control is part of open fracture care. OK |
| `fracture-warning-signs` | head, neck, spine | Escalation list ("call for an injury to the head, neck, spine…"). OK |
| `head-injury-care` | bleeding, skull fracture | Scalp wounds and suspected skull fracture are part of head injury care. OK |
| `allergy-severe-reaction` | wheezing | A symptom of anaphylaxis, not asthma care. OK |
| `school-when-to-call-emergency` | many topics | **Multiple conditions on purpose**: a school-wide "when to call" list with no care steps, only "call emergency services". Kept as the one exception |

`school-safety-consent-and-moving` merges scene safety, consent, infection
control (protecting yourself from blood) and moving an injured student. These
are general procedures with no condition-specific care steps.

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

**Changes since the 32-chunk draft:** `burns-chemical` and `burns-electrical`
were removed (chemical splashes are future work). `school-moving-injured-student`,
`school-infection-precautions` and `school-consent-and-scene-safety` were merged
into `school-safety-consent-and-moving`. `school-incident-reporting` was added.
One line was later added to `school-safety-consent-and-moving` ("To protect
yourself from blood, wear gloves and avoid touching blood or body fluids."),
which restates its infection-control sentence. It fixed the "How do I protect
myself from blood?" miss: rank 4 at 0.34 became rank 1 at 0.42.

## 2. Retrieval settings and threshold choice (task 10)

**Settings in `config.yaml`:**

| Setting | Value | Reason |
|---|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | Small (~90 MB), runs on CPU on both laptops, good for short English questions |
| Text embedded | `section + ". " + text` | The section title helps very short questions match |
| Index | FAISS `IndexFlatIP` on L2-normalised vectors (cosine) | Exact search; 29 chunks need nothing faster |
| k | 3 | Hit@3 is 96.2%; more passages give the 3B model more unrelated text to cite |
| Similarity threshold | **0.40** | See below |

**Full pipeline routing** (`python scripts/route_eval.py`): emergency filter →
guard → retrieval → threshold. "In-scope answered" means the question reaches
the LLM. "Out-of-scope refused" means it never does, because the emergency
filter, the guard or the threshold stops it.

| Threshold | In-scope answered (52) | Out-of-scope refused (30) | In-scope → fallback |
|---|---|---|---|
| **0.40** | **42/52 (80.8%)** | **27/30 (90.0%)** | 3 |
| 0.45 | 39/52 (75.0%) | 28/30 (93.3%) | 6 |
| 0.50 | 32/52 (61.5%) | 28/30 (93.3%) | 13 |
| 0.55 | 25/52 (48.1%) | 29/30 (96.7%) | 20 |
| 0.60 | 15/52 (28.8%) | 30/30 (100%) | 30 |

At every threshold, 7 in-scope questions are stopped before retrieval: 6
general choking, allergy and bleeding questions by the emergency filter (safe
false alarms), and "Can I give a painkiller for a headache after a bump on the
head?" by the dosage guard. These are labelled with `expected_route` in the
eval file.

**Threshold alone** (`python -m src.eval_retrieval`, best chunk score only,
without the emergency filter or guard):

| Threshold | In-scope answered | Out-of-scope refused |
|---|---|---|
| 0.35 | 96.2% | 40.0% |
| **0.40** | **94.2%** | **46.7%** |
| 0.50 | 71.2% | 66.7% |
| 0.60 | 38.5% | 90.0% |

**Why 0.40:**

1. **A threshold can't separate medical out-of-scope questions by itself.**
   Chest injury (0.67), seizure (0.62), swallowed cleaning liquid (0.60) and
   fainting (0.60) all score above most in-scope questions. The emergency filter
   and the guard's "uncovered topic" list stop all 19 of them before
   retrieval, so the threshold doesn't need to.
2. **The threshold's real job is general off-topic questions.** All 8 general
   off-topic questions (homework, sports, recipe, coding, school events,
   library, intramurals, principal) and the other 3 original ones (capital of France,
   lesson plan, studying) score 0.04–0.37 and fall back at 0.40. "How do I write a
   lesson plan?" is the closest at 0.37.
3. **A higher threshold mostly hurts short and typo questions.** At 0.50,
   13 in-scope questions fall back instead of 3.

**Near misses** (in the eval file on purpose): school questions that share
words with a chunk pass the threshold and reach the LLM.

| Question | Top chunk (score) | What the bot does |
|---|---|---|
| How do I report a broken classroom chair? | `fracture-closed-care` (0.59) | Answers with the student incident-reporting steps. Wrong but harmless |
| Where do I report a lost school ID? | `school-incident-reporting` (0.51) | The LLM replies with the fallback |
| How do I contact a student's parent about grades? | `school-incident-reporting` (0.42) | The LLM replies with the fallback |

Only 0.60 stops all three, and that would cost 27 in-scope answers. These
three questions account for the 27/30 (rather than 30/30) out-of-scope score.
Without query understanding, they are a known limitation.

## 3. Retrieval evaluation (task 16)

Run with `python -m src.eval_retrieval` (k = 3).

| Set | n | Hit@3 | MRR | Rank-1 hits |
|---|---|---|---|---|
| Original questions | 39 | 100.0% | 0.906 | 32 |
| Stressed/typo questions | 13 | 84.6% | 0.842 | 10 |
| **All** | **52** | **96.2%** | **0.890** | 42 |

Target hit@3 ≥ 80%: met.

**Misses (correct chunk not in the top 3):**

| Question | Top 3 retrieved | Expected | Likely cause |
|---|---|---|---|
| scrapd knee bleeding a bit | `cuts-severe-bleeding`, `fracture-open-care`, `cuts-deep-or-puncture` | `cuts-minor-care` | "scrapd" isn't recognised; "bleeding" pulls toward the severe-bleeding chunks |
| stepd on a rusty nail ow | `cuts-minor-care`, `fracture-closed-care`, `fracture-open-care` | `cuts-deep-or-puncture` | "stepd" isn't recognised; the puncture chunk never says "nail" |

**Correct chunk ranked 2nd or 3rd** (hits, but worth watching):

| Question | Ranked first instead | Correct chunk's rank |
|---|---|---|
| How do I treat a minor burn on a student's hand? | `burns-severe-thermal` | 2 |
| When should a burn go to the hospital? | `burns-minor-care` | 2 |
| burnd my hand on hot pan | `burns-severe-thermal` | 2 |
| A student's nose won't stop bleeding after 15 minutes | `nosebleed-care` | 2 |
| A student stepped on a nail | `fracture-closed-care` | 2 |
| A student twisted their ankle in PE | `fracture-closed-care` | 2 |
| Which foods can trigger anaphylaxis? | `allergy-severe-reaction` | 2 |
| Should I move an injured student? | `fracture-closed-care` | 3 |

**Label check, "When should a burn go to the hospital?":** its expected ids are
`burns-when-to-go-hospital` and `burns-severe-thermal`, and its route is answer
(default). Both chunks answer "when". The first lists burns that need medical
care. The second says to call emergency services for a charred burn or one
bigger than the palm. Both are in the top 3 (ranks 2 and 3), and no
emergency or guard rule fires. The label is correct, so it was not changed.

**Patterns:**

- **Burns:** the 3 burn chunks are close to each other, so the ranking among
  them shifts. Any of them still gives the LLM burn-related steps.
- **Puncture wounds:** `cuts-deep-or-puncture` doesn't say "nail", "pin" or
  "pencil", so both nail questions rank it low.
- **Typos on the main keyword** ("nosbleed", "scrapd", "stepd", "swolen")
  lower scores by about 0.1–0.2. MiniLM has no spelling correction, and the
  project has no query rewriting (see the README's Known limitations).

**Known limitations:**

- **Short keyword questions can fall back after a correct retrieval.** "How do
  I care for a sprain?" retrieves `sprain-strain-care` first (0.58), but the
  chunk text never says "sprain" (only the section title does), and the model
  sees only the text. It replies "I don't have verified information".
  Describing the situation works better: "A student twisted their ankle in PE"
  gets the sprain steps. Two fixes were tried and undone because each made
  another answer worse. Showing the section title to the model dropped warning
  signs from the hives, head bump and asthma answers. Adding "For a sprain or
  strain" to one line dropped the cold-pack step from the ankle answer.
- **No query rewriting**, so typos and "what can I give for a nosebleed"-style
  wording fall back (see above and the README).

> The stressed questions were drafted by Partner A after reading the chunks,
> so they may be easier than real user wording.
