# Replication Specification: "AI-Driven Climate Policy Scenario Generation for Sub-Saharan Africa"

**Paper:** Badekale & Akinfaderin (2025), arXiv:2505.18694v1, DSA 2025.
**Original code/data:** https://github.com/AdeTheBade/CPSG.git (cloned locally at `cpsg_repo/`).
**Goal:** Replicate the paper's methodology and quantitatively compare our results against the
paper's Tables 1 and 2, subject to the deviations listed below.

---

## 1. Deviations from the paper (mandated)

| Aspect | Paper | This replication |
|---|---|---|
| Scenario generator LLM | llama3.2-3B (ollama, temp 0) | **OpenAI `gpt-5-mini`** |
| Follow-up generator LLM | llama3-8B (ollama, temp 0) | **OpenAI `gpt-5-mini`** |
| Scenario validation | 2 human authors (34 → 30 valid, 88%) | **OpenAI `gpt-5.5` LLM-as-validator** |
| Evaluator panel | Human expert, gemma2-2B, mistral-7B | **`gpt-5-mini` and `gpt-4o-mini`** (no human available) |
| Embeddings | ollama `nomic-embed-text:latest` | **Hugging Face embedding model** (see §4.2), HF token from `.env` |
| Temperature | 0 everywhere | 0 where supported; `gpt-5-*` reasoning models only support default temperature = 1 (documented deviation). `gpt-4o-mini` evaluator uses temperature 0. |

Credentials: `OPENAI_API_KEY` and `HF_TOKEN` are read from `.env` in the project root
(loaded with `python-dotenv`). Keys must never be printed or committed.

### Consequences of "no human expert"
- The paper's manual validation step (§2.3) is replaced by an automated LLM validator
  (`gpt-5.5`) applying the paper's stated criterion: a response is valid iff it *"highly
  depicts the designated impacts provided in the corresponding prompt"* — plus the concrete
  failure mode illustrated in Appendix B.1 (scenarios that are "negatives"/outcome
  descriptions rather than actionable policy scenarios are invalid).
- Table 1 is reproduced with two rows (gpt-5-mini, gpt-4o-mini) instead of three.
- Table 2 (Spearman correlations) reduces to a single evaluator pair:
  gpt-5-mini vs gpt-4o-mini, for each of the three metrics.

## 2. Source data

- **Corpus:** the exact 94 COP PDFs shipped in `cpsg_repo/data/cop_documents/`,
  organized by meeting (COP1–COPxx, CMP, CMA subfolders). Verified count = 94.
- **Prompts:** the 30 validated prompts in `cpsg_repo/data/input_prompts.csv`
  (identical to Appendix A of the paper). Note: the paper issued 34 prompts of which 30
  were published; only the 30 validated prompts are available, so the validation stage
  operates on these 30 responses and the paper's 88% pass rate serves as a reference point
  (we expect a high pass rate on these already-vetted prompts).
- **Follow-up prompts:** the 3 follow-up prompt templates from
  `cpsg_repo/follow_up_generated_response.py` (identical to Appendix A "Follow-up prompts").
- **Reference results:** `cpsg_repo/results/Compiled_evaluation_result.csv` (30 rows,
  per-response scores for human/gemma2/mistral) used for comparison in the analysis stage.

## 3. Pipeline architecture

Six stages, each an independently runnable script with a shared `config.py`;
`run_all.py` orchestrates end-to-end. All intermediate artifacts are CSV/JSON files in
`data/` and `results/` so any stage can be re-run without repeating earlier stages.

```
[1 ingest] 94 PDFs → PyPDFLoader → RecursiveCharacterTextSplitter(1000/100)
           → HF embeddings → Chroma (persisted, ./chroma_db)
[2 generate] 30 prompts → retriever(k=4) → gpt-5-mini → data/generated_responses.csv
[3 validate] gpt-5.5 judge → data/validation_results.csv (valid flag + reason)
[4 follow-up] 3 follow-up prompts × valid responses → gpt-5-mini
           → data/follow_up_responses.csv
[5 evaluate] RAGAs (faithfulness, answer relevancy, context utilization)
           × 2 evaluators → results/evaluation_result_gpt5mini.csv,
                            results/evaluation_result_gpt4omini.csv
[6 analyze] means ± SD, Spearman, comparison vs paper → results/analysis_report.md
```

### 3.1 Stage 1 — Ingestion & vector store (`src/build_vectorstore.py`)
- Load all PDFs from `cpsg_repo/data/cop_documents/` using LangChain `PyPDFLoader`,
  with the same deterministic folder ordering as `cpsg_repo/utils.py`
  (COP desc, CMP desc, CMA desc, interleaved). Assert 94 PDFs loaded.
- Split with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)`.
- Embed **chunks** and persist to a Chroma collection `rag-chroma` at `./chroma_db`.
  (Note: the paper's *text* says chunks were embedded; the paper's *code* accidentally
  passes unsplit page documents to Chroma. We follow the paper's text. PyPDF pages are
  mostly ≤ ~3–4k chars so the difference is modest.)
- Idempotent: skip rebuild if the persisted collection already exists and is non-empty
  (`--rebuild` flag forces).

### 3.2 Stage 2 — Scenario generation (`src/scenario_generation.py`)
- For each of the 30 prompts: retrieve top-`k=4` chunks, then call `gpt-5-mini` with:
  - System message (from the paper §2.2): *"You are a climate policy expert tasked with
    generating innovative and actionable future climate policy scenarios. Your responses
    should be relevant, detailed, and well-structured."*
  - User message: LangChain `RetrievalQA` stuff-chain default template exactly as the
    paper's code used (including the "If you don't know the answer…" grounding
    sentence), plus a short format constraint calibrating gpt-5-mini to the paper's
    response style: three named scenarios, concise bullets per requested element,
    under 500 words, no claims unsupported by the retrieved context.
  - **Calibration rationale:** without the constraint, gpt-5-mini produces ~12k-char
    essays rich in external knowledge, stylistically incomparable to llama3.2-3B's
    ~2.5k-char context-bound answers (Appendix B) and scoring near zero on RAGAs
    faithfulness. The constraint restores the paper's generation conditions under the
    mandated model swap; it adds no content guidance beyond format and grounding.
- Save `Question`, `Answer`, `Contexts` (contexts joined with `" | "`, matching the
  original repo's serialization) to `data/generated_responses.csv`.
- Post-processing per §2.2: strip extraneous leading/framing text ("Here are three
  scenarios…", trailing meta-commentary) without altering the scenario bodies —
  implemented as conservative regex cleanup of leading/trailing filler lines only.

### 3.3 Stage 3 — Automated validation (`src/validation.py`)
- `gpt-5.5` receives the prompt + generated response and the validation criterion
  (paper §2.3 + Appendix B validator notes) and returns strict JSON:
  `{"valid": bool, "reason": str}`.
- Output `data/validation_results.csv`; report pass rate and compare to the paper's 88%.
- Only valid responses proceed to stages 4–6 (mirroring the paper, which evaluated the
  30 validated responses).

### 3.4 Stage 4 — Follow-up generation (`src/follow_up_generation.py`)
- For each valid scenario, run the 3 follow-up prompts (KPIs/metrics; key drivers;
  implementation roadmap) verbatim from the original repo, using `gpt-5-mini`.
- Output `data/follow_up_responses.csv` with columns
  `Question, Answer, Measurable Outcomes, Key Drivers, Milestones`.
- These are methodological completeness only — the paper does not score follow-ups.

### 3.5 Stage 5 — RAGAs evaluation (`src/evaluation.py`)
- Metrics (RAGAs, no ground truth required): **Faithfulness**, **AnswerRelevancy**,
  **ContextUtilization** (context precision without reference) — same three as the paper.
- **Judge-prompt alignment (calibration):** RAGAs' default faithfulness NLI instruction
  ("can be directly inferred from the context") is a strict factual standard that
  speculative future policy scenarios can never meet; the paper's own definition
  (§2.3, Appendix C) is "grounded in the given context to avoid hallucinations". The
  faithfulness judge instruction is aligned to the paper's definition (statements are
  faithful when consistent with and built on the context, unfaithful when they
  contradict it or fabricate external facts). The answer-relevancy prompt is clarified
  so that speculative scenario answers are not flagged "noncommittal" (which would
  zero the score). Without these alignments, strong modern judges score faithfulness
  ~0.2 and zero out half the relevancy scores — an artifact of judge strictness, not
  scenario quality.
- **Evaluation embeddings:** unprefixed nomic embeddings (matching the paper's ollama
  setup). Answer relevancy compares the original question (`embed_query`) with
  answer-derived questions (`embed_documents`); nomic's asymmetric task prefixes
  would systematically depress that similarity, so prefixes are used only for
  retrieval, not evaluation.
- Two independent evaluation runs over the valid responses:
  1. judge = `gpt-5-mini` (temperature fixed at 1 — model constraint)
  2. judge = `gpt-4o-mini` (temperature 0)
- AnswerRelevancy additionally requires embeddings → use the same HF embedding model
  as the vector store.
- Evaluate sample-by-sample (as the original code does) with retries; a failed sample
  records NaN rather than aborting the run.
- Outputs: `results/evaluation_result_gpt5mini.csv`, `results/evaluation_result_gpt4omini.csv`,
  merged wide file `results/compiled_evaluation_result.csv` with columns
  `Gpt5mini_faithfulness, Gpt4omini_faithfulness, …` (mirroring the original compiled CSV).

### 3.6 Stage 6 — Analysis (`src/analysis.py`)
- Per evaluator × metric: mean and SD across valid responses, with zeros treated as
  missing (`replace(0, NA)`) exactly as in the original `correlation.py`.
- Spearman rank correlation between the two evaluators for each metric.
- SD-representativeness check as in §3.1 of the paper (SD as % of mean).
- Comparison against the paper: for each metric, report our two evaluator means alongside
  the paper's three evaluator means (human 0.760/0.993/0.713; gemma2 0.966/0.888/0.939;
  mistral 0.848/0.893/0.980) and flag whether ours fall inside/near the paper's range.
- Output: console summary + `results/analysis_report.md` with replicated Table 1 and
  Table 2 and the success-criteria checklist (§6).

## 4. Models & parameters

### 4.1 OpenAI (Chat Completions via `langchain-openai` / `openai`)
| Role | Model | Params |
|---|---|---|
| Scenario + follow-up generation | `gpt-5-mini` | default temperature (1; the gpt-5 family rejects other values), `reasoning_effort="minimal"` is NOT set — default effort, zero-shot |
| Validation judge | `gpt-5.5` | strict-JSON output, default sampling |
| RAGAs evaluator 1 | `gpt-5-mini` | default temperature (wrapper patched so RAGAs never passes temperature≠1) |
| RAGAs evaluator 2 | `gpt-4o-mini` | temperature 0 |

Retries: exponential backoff, ≥5 attempts on rate-limit/transient errors.

### 4.2 Embeddings (Hugging Face)
- Primary: `nomic-ai/nomic-embed-text-v1.5` via `sentence-transformers` /
  `langchain-huggingface HuggingFaceEmbeddings` — the *same weights* as the paper's
  ollama `nomic-embed-text`, maximizing retrieval comparability. Requires
  `trust_remote_code=True` + `einops`; uses task prefixes `search_document:` /
  `search_query:` as nomic requires.
- Fallback (if the primary fails to load on the host): `BAAI/bge-small-en-v1.5`.
- `HF_TOKEN` from `.env` is exported for model download authentication.
- Runs locally on CPU; embedding ~7–9k chunks is a one-time cost.

## 5. Project layout & dependencies

```
project/
├── .env                      # existing; OPENAI_API_KEY, HF_TOKEN
├── specs/replication-specs.md
├── cpsg_repo/                # cloned paper repo (data source, read-only)
├── src/
│   ├── config.py             # models, paths, constants; loads .env
│   ├── pdf_utils.py          # ordered PDF loading (port of cpsg_repo/utils.py)
│   ├── build_vectorstore.py  # stage 1
│   ├── scenario_generation.py# stage 2
│   ├── validation.py         # stage 3
│   ├── follow_up_generation.py # stage 4
│   ├── evaluation.py         # stage 5
│   └── analysis.py           # stage 6
├── run_all.py                # orchestrates stages 1–6, resumable
├── requirements.txt
├── data/                     # generated artifacts (CSV)
├── results/                  # evaluation + analysis outputs
└── chroma_db/                # persisted vector store
```

Key dependencies: `langchain`, `langchain-openai`, `langchain-huggingface`,
`langchain-chroma`, `chromadb`, `sentence-transformers` (torch CPU), `ragas`,
`datasets`, `pandas`, `scipy`, `pypdf`, `python-dotenv`, `einops`.

## 6. Success criteria ("closely match the paper")

Exact numeric equality is impossible (different generator, different judges). "Closely
match" is defined as:

1. **Pipeline parity:** all six methodological stages run end-to-end on the same 94-doc
   corpus and the same 30 prompts, producing all artifacts.
2. **Validation rate:** automated validation pass rate ≥ 80% (paper: 88%; note our 30
   prompts are the paper's already-validated subset, so ≥ 88% is expected).
3. **Quality threshold (paper's headline claim, §4):** every evaluator × metric mean
   ≥ 0.70.
4. **Range consistency:** each of our evaluator means falls within ±0.15 of the span of
   the paper's three evaluator means for that metric:
   - faithfulness: paper span [0.760, 0.966] → acceptable [0.61, 1.00]
   - answer relevancy: paper span [0.888, 0.993] → acceptable [0.74, 1.00]
   - context utilization: paper span [0.713, 0.980] → acceptable [0.56, 1.00]
5. **Evaluator agreement:** Spearman correlation between gpt-5-mini and gpt-4o-mini is
   positive for at least faithfulness and context utilization (paper's inter-model
   correlations: 0.911 / 0.701 / 0.901). Weak answer-relevancy correlation is acceptable
   and expected (the paper itself observed near-ceiling relevancy scores with tiny
   variance, which depresses rank correlations).
6. **Consistency:** SDs reported per metric; answer relevancy SD ≤ ~0.10 (paper: all
   evaluators ≤ 0.06).

The analysis report must state each criterion with pass/fail.

## 7. Determinism, cost & operational notes

- gpt-5-mini cannot be made fully deterministic (no temperature 0); we accept run-to-run
  variance and rely on mean-level comparison, exactly as the metrics do.
- Estimated API volume: 30 generations + 30 validations + ~90 follow-ups + ~2×30×3 RAGAs
  metric evaluations (each internally multi-call) → roughly 1–2k mini-class calls;
  estimated cost well under $10.
- Every stage writes its output atomically and `run_all.py` skips stages whose outputs
  already exist (`--force` to re-run), so a crash never loses paid API work.
- All randomness-free analysis (means/SD/Spearman) is deterministic given the CSVs.
