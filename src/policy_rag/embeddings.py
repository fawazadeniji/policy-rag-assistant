from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from .config import Settings

DEFAULT_HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_embeddings(settings: Settings) -> Embeddings:
    hf_model_name = getattr(
        settings,
        "huggingface_embedding_model",
        DEFAULT_HF_EMBEDDING_MODEL,
    )
    hf_device = getattr(settings, "huggingface_device", "cpu")

    return HuggingFaceEmbeddings(
        model_name=hf_model_name,
        model_kwargs={"device": hf_device},
        encode_kwargs={"normalize_embeddings": True},
    )