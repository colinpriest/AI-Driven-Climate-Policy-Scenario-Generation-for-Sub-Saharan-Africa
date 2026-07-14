"""Stage 2 — generate climate policy scenarios via RAG with gpt-5-mini."""
import argparse
import re

import pandas as pd

import config
from build_vectorstore import get_vectorstore
from llm_utils import chat

# LangChain's RetrievalQA "stuff" chain default template, exactly as used by the
# paper's code (including the grounding sentence), plus a brief format constraint
# calibrating gpt-5-mini's output to the paper's response style (Appendix B:
# ~3 concise, bullet-pointed scenarios grounded in the retrieved COP context).
STUFF_TEMPLATE = (
    "Use the following pieces of context to answer the question at the end. "
    "If you don't know the answer, just say that you don't know, don't try to "
    "make up an answer. Base your answer on the provided context.\n\n"
    "{context}\n\n"
    "Question: {question}\n"
    "Format your answer as three named scenarios. For each scenario, give a few "
    "concise bullet points addressing the elements requested in the question, "
    "drawing on the provided context. Keep the whole answer under 500 words and "
    "do not add information that is not supported by the context.\n"
    "Helpful Answer:"
)

_FILLER_LINE = re.compile(
    r"^\s*(here (are|is)\b.*|sure[,!.].*|certainly[,!.].*|below (are|is)\b.*|"
    r"i hope (this|these)\b.*|let me know\b.*|these scenarios\b.*[.!]\s*)$",
    re.IGNORECASE,
)


def clean_response(text: str) -> str:
    """Paper §2.2: strip extraneous leading/trailing framing text only."""
    lines = text.strip().splitlines()
    while lines and (_FILLER_LINE.match(lines[0]) or not lines[0].strip()):
        lines.pop(0)
    while lines and (_FILLER_LINE.match(lines[-1]) or not lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).strip()


def generate(force: bool = False) -> pd.DataFrame:
    config.ensure_dirs()
    if config.GENERATED_RESPONSES_CSV.exists() and not force:
        print("Generated responses already exist — skipping (use --force to re-run).")
        return pd.read_csv(config.GENERATED_RESPONSES_CSV)

    prompts_df = pd.read_csv(config.INPUT_PROMPTS_CSV)
    questions = prompts_df["prompt"].tolist()
    print(f"Loaded {len(questions)} prompts")

    retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.RETRIEVER_K})

    rows = []
    for i, question in enumerate(questions, 1):
        docs = retriever.invoke(question)
        contexts = [d.page_content for d in docs]
        answer = chat(
            config.GENERATION_MODEL,
            [
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": STUFF_TEMPLATE.format(
                    context="\n\n".join(contexts), question=question)},
            ],
            temperature=0.0,
        )
        rows.append({
            "Question": question,
            "Answer": clean_response(answer),
            "Contexts": config.CONTEXT_SEPARATOR.join(contexts),
        })
        print(f"Generated {i}/{len(questions)}")

    df = pd.DataFrame(rows)
    df.to_csv(config.GENERATED_RESPONSES_CSV, index=False)
    print(f"Saved to {config.GENERATED_RESPONSES_CSV}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate scenarios with gpt-5-mini RAG.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    generate(force=args.force)
