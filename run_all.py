"""Orchestrate the full CPSG replication pipeline (stages 1-6). Resumable:
stages whose outputs exist are skipped unless --force is given."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full replication pipeline.")
    parser.add_argument("--force", action="store_true", help="Re-run all stages.")
    parser.add_argument("--skip-follow-ups", action="store_true",
                        help="Skip stage 4 (not needed for Tables 1-2).")
    args = parser.parse_args()

    import build_vectorstore
    import scenario_generation
    import validation
    import follow_up_generation
    import evaluation
    import analysis

    print("=== Stage 1: Build vector store ===")
    build_vectorstore.build(rebuild=args.force)

    print("\n=== Stage 2: Scenario generation (gpt-5-mini) ===")
    scenario_generation.generate(force=args.force)

    print("\n=== Stage 3: Validation (gpt-5.5) ===")
    validation.validate(force=args.force)

    if not args.skip_follow_ups:
        print("\n=== Stage 4: Follow-up generation (gpt-5-mini) ===")
        follow_up_generation.generate_follow_ups(force=args.force)

    print("\n=== Stage 5: RAGAs evaluation (gpt-5-mini + gpt-4o-mini) ===")
    evaluation.run_evaluation(force=args.force)

    print("\n=== Stage 6: Analysis ===")
    analysis.analyze()


if __name__ == "__main__":
    main()
