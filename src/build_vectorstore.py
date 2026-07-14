"""Stage 1 — ingest the 94 COP PDFs into a persisted Chroma vector store."""
import argparse
import shutil

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from embeddings import get_embeddings
from pdf_utils import load_pdfs


def vectorstore_exists() -> bool:
    if not config.CHROMA_DIR.exists():
        return False
    try:
        store = Chroma(
            collection_name=config.CHROMA_COLLECTION,
            persist_directory=str(config.CHROMA_DIR),
            embedding_function=get_embeddings(),
        )
        return store._collection.count() > 0
    except Exception:
        return False


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        persist_directory=str(config.CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def build(rebuild: bool = False) -> None:
    if config.CHROMA_DIR.exists() and rebuild:
        shutil.rmtree(config.CHROMA_DIR)

    if not rebuild and vectorstore_exists():
        print("Vector store already built — skipping (use --rebuild to force).")
        return

    documents, pdf_count = load_pdfs(config.COP_DOCUMENTS_DIR)
    if pdf_count != config.EXPECTED_PDF_COUNT:
        raise RuntimeError(
            f"Expected {config.EXPECTED_PDF_COUNT} PDFs, found {pdf_count}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print(f"Total number of document chunks: {len(chunks)}")

    embeddings = get_embeddings()
    store = Chroma(
        collection_name=config.CHROMA_COLLECTION,
        persist_directory=str(config.CHROMA_DIR),
        embedding_function=embeddings,
    )
    batch = 500
    for i in range(0, len(chunks), batch):
        store.add_documents(chunks[i:i + batch])
        print(f"Embedded {min(i + batch, len(chunks))}/{len(chunks)} chunks")
    print(f"Vector store persisted to {config.CHROMA_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the COP Chroma vector store.")
    parser.add_argument("--rebuild", action="store_true", help="Force a full rebuild.")
    args = parser.parse_args()
    build(rebuild=args.rebuild)
