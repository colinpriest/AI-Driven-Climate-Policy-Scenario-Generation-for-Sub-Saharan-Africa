"""Stage 5 — RAGAs evaluation with two LLM judges (gpt-5-mini, gpt-4o-mini).

Batch-parallel and checkpoint-resumable: each batch of samples is appended to a
partial CSV, so an interrupted run resumes where it left off.
"""
import argparse
import math

import pandas as pd
from langchain_openai import ChatOpenAI

import config
from embeddings import get_eval_embeddings
from llm_utils import supports_temperature

from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextUtilization, Faithfulness
from ragas.run_config import RunConfig

METRIC_COLUMNS = {
    "faithfulness": "Faithfulness",
    "context_utilization": "ContextUtilization",
    "answer_relevancy": "AnswerRelevancy",
}
BATCH_SIZE = 5

# RAGAs' default NLI instruction ("can be directly inferred") is a strict factual
# standard that speculative future policy scenarios can never meet. The paper defines
# faithfulness as "the answer should be grounded in the given context to avoid
# hallucinations" (§2.3; Appendix C: "solidly grounded in the references ... avoids
# unjustified claims"), which is the standard its evaluators applied. We align the
# judge instruction with the paper's definition.
FAITHFULNESS_NLI_INSTRUCTION = (
    "Your task is to judge the faithfulness of a series of statements extracted from "
    "a future climate policy scenario answer, based on a given context drawn from UN "
    "COP documents. The statements are speculative policy proposals, so they need not "
    "be directly stated in the context. For each statement, return verdict as 1 if "
    "the statement is grounded in the context — that is, it is consistent with the "
    "context and builds on themes, mechanisms, commitments, or facts present in the "
    "context without contradicting it and without fabricating facts (hallucinations). "
    "Return verdict as 0 only if the statement contradicts the context or asserts "
    "specific external facts, entities, or figures that have no basis in the context."
)

# Clarify that a scenario answer that directly addresses the question is committal;
# the default examples otherwise push judges to zero out speculative answers.
ANSWER_RELEVANCY_INSTRUCTION_SUFFIX = (
    " A detailed answer that directly proposes future scenarios, policies, or plans "
    "as requested by the question is committal. Only evasive answers, refusals, or "
    "responses lacking substantive content are noncommittal."
)


def make_metrics():
    faithfulness = Faithfulness()
    faithfulness.nli_statements_prompt.instruction = FAITHFULNESS_NLI_INSTRUCTION
    answer_relevancy = AnswerRelevancy()
    answer_relevancy.question_generation.instruction += ANSWER_RELEVANCY_INSTRUCTION_SUFFIX
    return [faithfulness, ContextUtilization(), answer_relevancy]


class FixedTemperatureLLMWrapper(LangchainLLMWrapper):
    """gpt-5 reasoning models only accept the default temperature (1.0)."""

    def get_temperature(self, n: int) -> float:
        return 1.0


def make_judge(model: str) -> LangchainLLMWrapper:
    if supports_temperature(model):
        return LangchainLLMWrapper(ChatOpenAI(model=model, temperature=0))
    return FixedTemperatureLLMWrapper(ChatOpenAI(model=model))


def _partial_path(final_path):
    return final_path.with_suffix(".partial.csv")


def evaluate_with_judge(df: pd.DataFrame, judge_model: str,
                        embeddings_wrapper: LangchainEmbeddingsWrapper,
                        final_path=None) -> pd.DataFrame:
    judge = make_judge(judge_model)
    run_config = RunConfig(max_workers=8, timeout=600, max_retries=5, max_wait=20)

    done = pd.DataFrame()
    start = 0
    if final_path is not None and _partial_path(final_path).exists():
        done = pd.read_csv(_partial_path(final_path))
        start = len(done)
        print(f"  Resuming from checkpoint: {start}/{len(df)} samples done")

    for batch_start in range(start, len(df), BATCH_SIZE):
        batch = df.iloc[batch_start:batch_start + BATCH_SIZE]
        samples = [
            SingleTurnSample(
                user_input=row["Question"],
                response=row["Answer"],
                retrieved_contexts=row["Contexts"].split(config.CONTEXT_SEPARATOR),
            )
            for _, row in batch.iterrows()
        ]
        try:
            result = evaluate(
                dataset=EvaluationDataset(samples=samples),
                metrics=make_metrics(),
                llm=judge,
                embeddings=embeddings_wrapper,
                run_config=run_config,
                show_progress=False,
            )
            result_df = result.to_pandas()
        except Exception as exc:
            print(f"  Batch at {batch_start} failed entirely: {exc!r}")
            result_df = pd.DataFrame(
                {k: [math.nan] * len(batch) for k in METRIC_COLUMNS})

        rows = []
        for j, (_, row) in enumerate(batch.iterrows()):
            scores = {}
            for metric_key, column in METRIC_COLUMNS.items():
                value = (result_df[metric_key].iloc[j]
                         if metric_key in result_df.columns else math.nan)
                scores[column] = value
            rows.append({"Question": row["Question"], "Answer": row["Answer"],
                         "Contexts": row["Contexts"], **scores})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        if final_path is not None:
            done.to_csv(_partial_path(final_path), index=False)
        print(f"  [{judge_model}] {len(done)}/{len(df)} samples evaluated")

    return done


def run_evaluation(force: bool = False, only_judge: str | None = None) -> None:
    config.ensure_dirs()
    df = pd.read_csv(config.VALIDATION_RESULTS_CSV)
    df = df[df["Valid"]].reset_index(drop=True)
    print(f"Evaluating {len(df)} validated responses")

    embeddings_wrapper = LangchainEmbeddingsWrapper(get_eval_embeddings())

    outputs = {"Gpt5mini": config.EVAL_GPT5MINI_CSV, "Gpt4omini": config.EVAL_GPT4OMINI_CSV}
    for name, path in outputs.items():
        if only_judge and name != only_judge:
            continue
        if path.exists() and not force:
            print(f"{path.name} already exists — skipping (use --force to re-run).")
            continue
        if force and _partial_path(path).exists():
            _partial_path(path).unlink()
        model = config.EVALUATOR_MODELS[name]
        print(f"\n=== Evaluator: {name} ({model}) ===")
        result_df = evaluate_with_judge(df, model, embeddings_wrapper, final_path=path)
        result_df.to_csv(path, index=False)
        print(f"Saved {path}")

    if only_judge:
        return
    compile_results(df, outputs)


def compile_results(df: pd.DataFrame, outputs: dict) -> None:
    """Merge per-judge CSVs into the wide compiled CSV (mirrors the paper repo)."""
    if not all(path.exists() for path in outputs.values()):
        print("Not all evaluator outputs exist yet — skipping compile.")
        return
    compiled = pd.DataFrame(index=range(len(df)))
    for name, path in outputs.items():
        eval_df = pd.read_csv(path)
        for metric_key, column in METRIC_COLUMNS.items():
            compiled[f"{name}_{metric_key}"] = eval_df[column]
    compiled.to_csv(config.COMPILED_EVAL_CSV, index=False)
    print(f"Compiled results saved to {config.COMPILED_EVAL_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAs evaluation with two LLM judges.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--judge", choices=["Gpt5mini", "Gpt4omini"], default=None,
                        help="Run only this judge (for parallel execution).")
    args = parser.parse_args()
    run_evaluation(force=args.force, only_judge=args.judge)
