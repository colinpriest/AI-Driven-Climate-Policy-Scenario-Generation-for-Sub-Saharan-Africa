# CPSG Replication — AI-Driven Climate Policy Scenario Generation for Sub-Saharan Africa

Replication of Badekale & Akinfaderin (2025), *AI-Driven Climate Policy Scenario
Generation for Sub-Saharan Africa* (arXiv:2505.18694, DSA 2025), using OpenAI models
instead of local ollama models and automated LLM validation instead of human experts.
See [specs/replication-specs.md](specs/replication-specs.md) for the full specification
and [results/analysis_report.md](results/analysis_report.md) for the final report.

![Six-stage replication pipeline: document ingestion and vectorization, RAG scenario generation, automated validation, multi-worker follow-ups, RAGAs evaluation, and comparative analysis against the paper](project-pipeline.png)

## Deviations from the paper

| Role | Paper | This replication |
|---|---|---|
| Scenario + follow-up generator | llama3.2-3B / llama3-8B (ollama) | OpenAI `gpt-5-mini` |
| Scenario validation | 2 human authors | OpenAI `gpt-5.5` LLM-as-validator |
| Evaluator panel | Human expert, gemma2-2B, mistral-7B | `gpt-5-mini` and `gpt-4o-mini` |
| Embeddings | ollama `nomic-embed-text` | HF `nomic-ai/nomic-embed-text-v1.5` (same weights, local) |

## Results (vs paper Table 1)

30 prompts → 27 validated by gpt-5.5 (90%; paper: 30/34, 88%) → RAGAs evaluation.
15/16 success criteria passed (the miss: gpt-4o-mini faithfulness 0.695 vs the 0.70
threshold, within judge run-to-run variance; see report).

| Evaluator | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| gpt-5-mini | 0.902 ± 0.106 | 0.826 ± 0.037 | 1.000 ± 0.000 |
| gpt-4o-mini | 0.695 ± 0.299 | 0.795 ± 0.042 | 0.993 ± 0.037 |
| *Paper: Human* | *0.760 ± 0.081* | *0.993 ± 0.037* | *0.713 ± 0.101* |
| *Paper: gemma2-2B* | *0.966 ± 0.102* | *0.888 ± 0.057* | *0.939 ± 0.184* |
| *Paper: mistral-7B* | *0.848 ± 0.271* | *0.893 ± 0.050* | *0.980 ± 0.108* |

Spearman between judges (paper Table 2 analogue): answer relevancy 0.635 (p<0.001),
faithfulness 0.138, context utilization undefined (gpt-5-mini constant at the 1.0
ceiling).

### Calibrations required by the model swap (documented in spec §3.2/§3.5)

1. **Generation format constraint** — unconstrained gpt-5-mini writes ~12k-char
   knowledge-rich essays that score ~0.2 RAGAs faithfulness; the template constrains
   output to the paper's style (three named scenarios, concise bullets, <500 words,
   grounded in retrieved context).
2. **Judge-prompt alignment** — RAGAs' strict "directly inferred" NLI standard and its
   "noncommittal" zero-flag are miscalibrated for speculative scenario text; judge
   instructions were aligned to the paper's own §2.3 metric definitions.
3. **Symmetric evaluation embeddings** — nomic task prefixes are used for retrieval
   only; RAGAs answer relevancy compares `embed_query` vs `embed_documents` outputs,
   so asymmetric prefixes would depress the score.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
# .env in the project root must contain OPENAI_API_KEY and HF_TOKEN
git clone https://github.com/AdeTheBade/CPSG.git cpsg_repo   # paper's corpus + prompts
```

Note: `requirements.txt` pins the langchain 0.3 line — ragas 0.2.x is incompatible
with langchain 1.x.

## Run

```powershell
.venv\Scripts\python run_all.py            # full pipeline, resumable (skips existing outputs)
.venv\Scripts\python run_all.py --force    # re-run everything
```

Stages can also be run individually from `src/`:

| Stage | Script | Notes |
|---|---|---|
| 1. Ingest 94 COP PDFs → Chroma | `build_vectorstore.py` | `--rebuild` to force; ~12.5k chunks, CPU embedding |
| 2. Scenario generation (RAG) | `scenario_generation.py` | `--force` |
| 3. Validation (gpt-5.5) | `validation.py` | `--force` |
| 4. Follow-ups (KPIs/drivers/roadmaps) | `follow_up_generation.py` | `--force`; parallel, 8 workers |
| 5. RAGAs evaluation | `evaluation.py` | `--judge Gpt5mini\|Gpt4omini` to run one judge (parallelizable); checkpoint-resumable via `.partial.csv` |
| 6. Analysis vs paper | `analysis.py` | writes `results/analysis_report.md` |

## Outputs

- `data/generated_responses.csv` — 30 RAG-generated policy scenarios (gpt-5-mini)
- `data/validation_results.csv` — gpt-5.5 validity verdicts with reasons
- `data/follow_up_responses.csv` — KPIs / key drivers / roadmaps per valid scenario
- `results/evaluation_result_gpt5mini.csv`, `results/evaluation_result_gpt4omini.csv`
  — per-response RAGAs scores (faithfulness, answer relevancy, context utilization)
- `results/compiled_evaluation_result.csv` — wide format mirroring the paper repo
- `results/analysis_report.md` — replicated Tables 1 & 2 + success-criteria checklist
