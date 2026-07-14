"""Stage 4 — follow-up responses (KPIs, key drivers, roadmap) with gpt-5-mini."""
import argparse

import pandas as pd

import config
from llm_utils import chat

# Verbatim from cpsg_repo/follow_up_generated_response.py (paper Appendix A)
FOLLOW_UP_PROMPTS = {
    "Measurable Outcomes": (
        "Considering the following climate policy scenarios:\n'{scenario}',\n"
        "what specific metrics can be used to measure the success of each scenario?\n"
        "Identify Key Performance Indicators (KPIs) that track progress and milestones "
        "that indicate meaningful advancements.\n"
        "Present the metrics in a structured format with justifications for each."
    ),
    "Key Drivers": (
        "For the given climate policy scenarios:\n'{scenario}',\n"
        "identify the key drivers that will influence the success or failure of each "
        "scenario.\nConsider factors such as economic conditions, policy frameworks, "
        "technology readiness, public perception, and environmental constraints.\n"
        "Additionally, analyze how these key drivers interact with each other, "
        "highlighting dependencies or feedback loops that could impact the scenario."
    ),
    "Milestones": (
        "For each of the climate policy scenarios presented:\n'{scenario}',\n"
        "outline a clear implementation roadmap with well-defined milestones.\n"
        "Define short-term (0-2 years), medium-term (3-7 years), and long-term "
        "(8+ years) milestones.\nHighlight critical decision points, dependencies, "
        "and risks that could impact progress.\nProvide specific action steps that "
        "should be taken at each milestone to ensure scenario success."
    ),
}


def generate_follow_ups(force: bool = False) -> pd.DataFrame:
    config.ensure_dirs()
    if config.FOLLOW_UP_RESPONSES_CSV.exists() and not force:
        print("Follow-up responses already exist — skipping (use --force to re-run).")
        return pd.read_csv(config.FOLLOW_UP_RESPONSES_CSV)

    df = pd.read_csv(config.VALIDATION_RESULTS_CSV)
    df = df[df["Valid"]].reset_index(drop=True)
    print(f"Generating follow-ups for {len(df)} valid scenarios")

    from concurrent.futures import ThreadPoolExecutor

    def one_call(task):
        column, i, scenario = task
        response = chat(
            config.GENERATION_MODEL,
            [{"role": "user", "content": FOLLOW_UP_PROMPTS[column].format(scenario=scenario)}],
            temperature=0.0,
        )
        print(f"  {column}: {i + 1}/{len(df)}")
        return column, i, response

    tasks = [(column, i, scenario)
             for column in FOLLOW_UP_PROMPTS
             for i, scenario in enumerate(df["Answer"])]
    for column in FOLLOW_UP_PROMPTS:
        df[column] = ""
    with ThreadPoolExecutor(max_workers=8) as pool:
        for column, i, response in pool.map(one_call, tasks):
            df.loc[i, column] = response

    df.to_csv(config.FOLLOW_UP_RESPONSES_CSV, index=False)
    print(f"Saved to {config.FOLLOW_UP_RESPONSES_CSV}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate follow-up responses.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    generate_follow_ups(force=args.force)
