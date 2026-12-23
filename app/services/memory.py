"""Pinecone policy retrieval and thread-isolated semantic memory. No offline fallback."""

import hashlib
import time
from functools import lru_cache

from app.config import settings

DIM = 1024


@lru_cache(maxsize=1)
def client():
    """Connect to Pinecone"""
    from pinecone import Pinecone

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required")
    return Pinecone(api_key=settings.pinecone_api_key)


@lru_cache(maxsize=1)
def get_index():
    """Get the index from Pinecone"""
    from pinecone import ServerlessSpec

    pc = client()

    # Create index if not exists
    if settings.pinecone_index not in pc.list_indexes().names():
        pc.create_index(
            name=settings.pinecone_index,
            dimension=DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud, region=settings.pinecone_region
            ),
        )

    # Wait for 120 seconds for Pinecone to start the index
    for _ in range(60):
        info = pc.describe_index(settings.pinecone_index)
        if info.dimension != DIM:
            raise RuntimeError(
                f"Pinecone index has dimension {info.dimension}; expected {DIM}"
            )
        if info.status.get("ready"):
            return pc.Index(settings.pinecone_index)
        time.sleep(2)
    raise RuntimeError("Pinecone index not ready within 120 seconds")


@lru_cache(maxsize=1)
def embed_model():
    """Initilaize the embedding model"""
    from langchain_openai import OpenAIEmbeddings

    if not settings.openai_api_key.strip():
        raise RuntimeError("OPENAI_API_KEY is required")
    return OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.openai_embed_model,
        dimensions=DIM,
    )


def embedding(text: str):
    """Embed a text"""
    vector = embed_model().embed_query(text)
    if len(vector) != DIM:
        raise RuntimeError("Embedding dimension mismatch")
    return vector


def seed_policies(docs: list[dict]):
    """Embed data in `knowledge_documents` table, then add to Pinecone (see app/db.py)"""
    idx = get_index()
    for doc in docs:
        content = f"{doc['title']}\n{doc['body']}"
        idx.upsert(
            vectors=[
                {
                    "id": str(doc["id"]),
                    "values": embedding(content),
                    "metadata": {"text": content, "title": doc["title"]},
                }
            ],
            namespace="company-policy",
        )
    return {"indexed": len(docs), "namespace": "company-policy"}


def search_policies(question: str, top_k=4):
    """Retrive top_k relevant policy documents"""
    result = get_index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="company-policy",
    )
    return [
        m.metadata["text"]
        for m in result.matches
        if m.metadata and m.metadata.get("text")
    ]


def upsert_fact(thread_id: str, key, value):
    """Store or update a thread-scoped customer fact in Pinecone."""
    text = f"{key}: {value}"
    vector_id = hashlib.sha256(f"{thread_id}:{key}".encode()).hexdigest()
    get_index().upsert(
        vectors=[
            {
                "id": vector_id,
                "values": embedding(text),
                "metadata": {"text": text, "thread_id": thread_id, "key": key},
            }
        ],
        namespace="customer-memory",
    )


def search_facts(thread_id: str, question: str, top_k=5):
    """Retrieve the top-k semantic data for a specific thread."""
    result = get_index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="customer-memory",
        filter={"thread_id": {"$eq": thread_id}},
    )
    return [
        m.metadata["text"]
        for m in result.matches
        if m.metadata and m.metadata.get("text")
    ]
