"""Hugging Face embeddings with nomic primary / bge fallback (spec §4.2)."""
from langchain_core.embeddings import Embeddings

import config


class PrefixedEmbeddings(Embeddings):
    """Wraps an embedding model, adding task prefixes required by nomic-embed."""

    def __init__(self, base: Embeddings, doc_prefix: str = "", query_prefix: str = ""):
        self.base = base
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts):
        return self.base.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text):
        return self.base.embed_query(self.query_prefix + text)


def _load_base() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    try:
        base = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_PRIMARY,
            model_kwargs={"trust_remote_code": True},
            encode_kwargs={"normalize_embeddings": True},
        )
        print(f"Using embedding model: {config.EMBEDDING_MODEL_PRIMARY}")
        return base
    except Exception as exc:  # model load failure on this host
        print(f"Primary embedding model failed ({exc!r}); "
              f"falling back to {config.EMBEDDING_MODEL_FALLBACK}")
        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_FALLBACK,
            encode_kwargs={"normalize_embeddings": True},
        )


def get_embeddings() -> Embeddings:
    """Retrieval embeddings: nomic task prefixes for asymmetric search."""
    return PrefixedEmbeddings(_load_base(), doc_prefix="search_document: ",
                              query_prefix="search_query: ")


def get_eval_embeddings() -> Embeddings:
    """Evaluation embeddings: no prefixes, matching the paper's ollama setup.

    RAGAs' answer relevancy compares the original question (embed_query) against
    questions generated from the answer (embed_documents); asymmetric prefixes
    would systematically depress that similarity.
    """
    return _load_base()
