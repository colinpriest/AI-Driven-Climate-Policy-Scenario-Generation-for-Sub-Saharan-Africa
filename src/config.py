"""Shared configuration for the CPSG replication pipeline."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Make the HF token visible to huggingface_hub under both common names
if os.getenv("HF_TOKEN") and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.environ["HF_TOKEN"]

# --- Paths -----------------------------------------------------------------
CPSG_REPO_DIR = PROJECT_ROOT / "cpsg_repo"
COP_DOCUMENTS_DIR = CPSG_REPO_DIR / "data" / "cop_documents"
INPUT_PROMPTS_CSV = CPSG_REPO_DIR / "data" / "input_prompts.csv"
PAPER_COMPILED_RESULTS_CSV = CPSG_REPO_DIR / "results" / "Compiled_evaluation_result.csv"

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

GENERATED_RESPONSES_CSV = DATA_DIR / "generated_responses.csv"
VALIDATION_RESULTS_CSV = DATA_DIR / "validation_results.csv"
FOLLOW_UP_RESPONSES_CSV = DATA_DIR / "follow_up_responses.csv"
EVAL_GPT5MINI_CSV = RESULTS_DIR / "evaluation_result_gpt5mini.csv"
EVAL_GPT4OMINI_CSV = RESULTS_DIR / "evaluation_result_gpt4omini.csv"
COMPILED_EVAL_CSV = RESULTS_DIR / "compiled_evaluation_result.csv"
ANALYSIS_REPORT_MD = RESULTS_DIR / "analysis_report.md"

# --- Models ----------------------------------------------------------------
GENERATION_MODEL = "gpt-5-mini"       # scenario + follow-up generation
VALIDATION_MODEL = "gpt-5.5"          # LLM-as-validator (replaces human authors)
EVALUATOR_MODELS = {
    "Gpt5mini": "gpt-5-mini",
    "Gpt4omini": "gpt-4o-mini",
}

# Hugging Face embeddings: primary matches the paper's nomic-embed-text weights
EMBEDDING_MODEL_PRIMARY = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_MODEL_FALLBACK = "BAAI/bge-small-en-v1.5"

# --- RAG parameters (paper §2.1–2.2) ----------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVER_K = 4
CHROMA_COLLECTION = "rag-chroma"
EXPECTED_PDF_COUNT = 94

CONTEXT_SEPARATOR = " | "  # matches the original repo's CSV serialization

SYSTEM_PROMPT = (
    "You are a climate policy expert tasked with generating innovative and "
    "actionable future climate policy scenarios. Your responses should be "
    "relevant, detailed, and well-structured."
)

# Paper reference values (Tables 1 and 2) for the analysis stage
PAPER_TABLE1 = {
    "Human": {"faithfulness": (0.760, 0.081), "answer_relevancy": (0.993, 0.037),
              "context_utilization": (0.713, 0.101)},
    "gemma2-2B": {"faithfulness": (0.966, 0.102), "answer_relevancy": (0.888, 0.057),
                  "context_utilization": (0.939, 0.184)},
    "mistral-7B": {"faithfulness": (0.848, 0.271), "answer_relevancy": (0.893, 0.050),
                   "context_utilization": (0.980, 0.108)},
}
PAPER_TABLE2 = {
    ("mistral-7B", "gemma2-2B"): {"faithfulness": 0.911, "answer_relevancy": 0.701,
                                  "context_utilization": 0.901},
    ("Human", "gemma2-2B"): {"faithfulness": 0.814, "answer_relevancy": 0.311,
                             "context_utilization": 0.859},
    ("Human", "mistral-7B"): {"faithfulness": 0.919, "answer_relevancy": 0.311,
                              "context_utilization": 0.401},
}
PAPER_VALIDATION_RATE = 30 / 34  # 88%


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
