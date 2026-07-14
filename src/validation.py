"""Stage 3 — automated scenario validation with gpt-5.5 (replaces human authors)."""
import argparse

import pandas as pd

import config
from llm_utils import chat_json

VALIDATOR_SYSTEM = (
    "You are a rigorous climate policy reviewer validating AI-generated climate "
    "policy scenarios for Sub-Saharan Africa. A response is VALID only if it highly "
    "depicts the designated impacts and considerations requested in the prompt, i.e. "
    "it presents plausible, actionable future POLICY scenarios that directly address "
    "the specific elements the prompt asks for (e.g., policy incentives, financing "
    "mechanisms, regulatory frameworks).\n\n"
    "A response is INVALID if it fails to address the prompt's designated impacts, or "
    "if its scenarios are 'negatives' — descriptions of outcomes that would result "
    "from a LACK of policy or failed policy execution (e.g., an 'energy poverty trap' "
    "narrative) rather than actionable policy scenarios. Off-topic, vague, or "
    "unrealistic scenario sets are also invalid.\n\n"
    'Respond with a JSON object only: {"valid": true|false, "reason": "<one or two '
    'sentences>"}'
)

VALIDATOR_USER_TEMPLATE = (
    "PROMPT GIVEN TO THE SCENARIO GENERATOR:\n{question}\n\n"
    "GENERATED RESPONSE TO VALIDATE:\n{answer}\n\n"
    "Is this response valid? Reply with the JSON object only."
)


def validate(force: bool = False) -> pd.DataFrame:
    config.ensure_dirs()
    if config.VALIDATION_RESULTS_CSV.exists() and not force:
        print("Validation results already exist — skipping (use --force to re-run).")
        return pd.read_csv(config.VALIDATION_RESULTS_CSV)

    df = pd.read_csv(config.GENERATED_RESPONSES_CSV)
    results = []
    for i, row in df.iterrows():
        verdict = chat_json(
            config.VALIDATION_MODEL,
            [
                {"role": "system", "content": VALIDATOR_SYSTEM},
                {"role": "user", "content": VALIDATOR_USER_TEMPLATE.format(
                    question=row["Question"], answer=row["Answer"])},
            ],
        )
        results.append({
            "Question": row["Question"],
            "Answer": row["Answer"],
            "Contexts": row["Contexts"],
            "Valid": bool(verdict.get("valid", False)),
            "Reason": verdict.get("reason", ""),
        })
        print(f"Validated {i + 1}/{len(df)}: "
              f"{'VALID' if results[-1]['Valid'] else 'INVALID'}")

    out = pd.DataFrame(results)
    out.to_csv(config.VALIDATION_RESULTS_CSV, index=False)
    rate = out["Valid"].mean()
    print(f"Validation pass rate: {out['Valid'].sum()}/{len(out)} "
          f"({rate:.0%}) — paper: 30/34 (88%)")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate generated scenarios with gpt-5.5.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    validate(force=args.force)
