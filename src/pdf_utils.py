"""Ordered COP PDF loading — port of cpsg_repo/utils.py (same deterministic order)."""
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def _sort_key(folder_name: str):
    match = re.match(r"(COP|CMP|CMA)(\d+)", folder_name)
    if match:
        conference_type, number = match.group(1), int(match.group(2))
        order = {"COP": 0, "CMP": 1, "CMA": 2}[conference_type]
        return (order, -number)
    return (3, folder_name)


def ordered_subfolders(pdf_folder_path: Path) -> list[Path]:
    subfolders = [p for p in pdf_folder_path.iterdir() if p.is_dir()]
    cop = sorted([p for p in subfolders if "COP" in p.name], key=lambda p: _sort_key(p.name))
    cmp_ = sorted([p for p in subfolders if "CMP" in p.name], key=lambda p: _sort_key(p.name))
    cma = sorted([p for p in subfolders if "CMA" in p.name], key=lambda p: _sort_key(p.name))

    final_order: list[Path] = []
    for i in range(max(len(cop), len(cmp_), len(cma))):
        for group in (cop, cmp_, cma):
            if i < len(group):
                final_order.append(group[i])
    return final_order


def load_pdfs(pdf_folder_path: Path):
    """Load PDFs from subfolders in the paper's deterministic order.

    Returns (documents, pdf_count) where documents is a list of per-page
    LangChain Documents.
    """
    if not pdf_folder_path.exists():
        raise FileNotFoundError(f"The folder {pdf_folder_path} does not exist.")

    documents = []
    pdf_count = 0
    for subfolder in ordered_subfolders(pdf_folder_path):
        for pdf_path in sorted(subfolder.glob("*.pdf")):
            documents.extend(PyPDFLoader(str(pdf_path)).load())
            pdf_count += 1
        print(f"Processed folder: {subfolder.name}")
    print(f"Total number of PDFs ingested: {pdf_count}")
    return documents, pdf_count
