#!/usr/bin/env python3
"""Supabase Data API + pgvector + LangChain demonstration.

This is the closest reconstruction of the tutorial section:
- Supabase hosts PostgreSQL and pgvector.
- SQL defines `documents` and the `match_documents` RPC function.
- LangChain's SupabaseVectorStore handles ingestion and similarity retrieval.
- A free local Hugging Face model generates 384-dimensional embeddings.

Run the matching SQL file before this script:
    schema_local_384.sql
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from supabase import Client, create_client


SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        page_content=(
            "Supabase is a managed backend platform built around PostgreSQL. "
            "It provides a database, authentication, storage, APIs, and other "
            "services for web and AI applications."
        ),
        metadata={"source": "supabase_intro", "topic": "supabase"},
    ),
    Document(
        page_content=(
            "pgvector is a PostgreSQL extension that adds vector columns, "
            "distance operators, and approximate nearest-neighbor indexes. "
            "It can store embeddings and perform semantic similarity search."
        ),
        metadata={"source": "pgvector_intro", "topic": "pgvector"},
    ),
    Document(
        page_content=(
            "A RAG system embeds document chunks and stores the vectors in a "
            "vector database. At query time, it embeds the question, retrieves "
            "similar chunks, and sends the retrieved text to an LLM."
        ),
        metadata={"source": "rag_pipeline", "topic": "rag"},
    ),
    Document(
        page_content=(
            "HNSW is a graph-based approximate nearest-neighbor index. It can "
            "make vector retrieval much faster for large collections while "
            "trading a small amount of recall for lower latency."
        ),
        metadata={"source": "hnsw_intro", "topic": "indexing"},
    ),
]


def required_env(name: str, *fallback_names: str) -> str:
    """Read a required environment variable, allowing compatibility aliases."""
    for candidate in (name, *fallback_names):
        value = os.getenv(candidate)
        if value:
            return value
    accepted = ", ".join((name, *fallback_names))
    raise RuntimeError(f"Missing environment variable. Set one of: {accepted}")


def create_embeddings() -> HuggingFaceEmbeddings:
    model_name = os.getenv(
        "HF_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(
    client: Client,
    embeddings: HuggingFaceEmbeddings,
) -> SupabaseVectorStore:
    return SupabaseVectorStore(
        client=client,
        embedding=embeddings,
        table_name=os.getenv("SUPABASE_TABLE", "documents"),
        query_name=os.getenv("SUPABASE_QUERY_FUNCTION", "match_documents"),
    )


def ingest_documents(
    client: Client,
    embeddings: HuggingFaceEmbeddings,
    documents: Sequence[Document],
) -> SupabaseVectorStore:
    """Embed and insert documents into the Supabase table."""
    return SupabaseVectorStore.from_documents(
        documents=list(documents),
        embedding=embeddings,
        client=client,
        table_name=os.getenv("SUPABASE_TABLE", "documents"),
        query_name=os.getenv("SUPABASE_QUERY_FUNCTION", "match_documents"),
    )


def print_results(results: Sequence[Document]) -> None:
    if not results:
        print("No documents were retrieved.")
        return

    print(f"\nRetrieved {len(results)} document(s):")
    for index, document in enumerate(results, start=1):
        print(f"\n[{index}] source={document.metadata.get('source', 'unknown')}")
        print(f"    topic={document.metadata.get('topic', 'unknown')}")
        print(f"    {document.page_content}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Store and retrieve documents with Supabase pgvector."
    )
    parser.add_argument(
        "--query",
        default="How does pgvector help a RAG system?",
        help="Natural-language query to embed and search.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of documents to retrieve.",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Search the existing table without inserting sample documents.",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Optional metadata filter, for example: rag or pgvector.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    try:
        supabase_url = required_env("SUPABASE_URL")
        secret_key = required_env(
            "SUPABASE_SERVICE_ROLE_KEY",
            "SUPABASE_SECRET_KEY",
            "SUPABASE_KEY",
        )
    except RuntimeError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    client = create_client(supabase_url, secret_key)
    embeddings = create_embeddings()

    try:
        if args.skip_ingest:
            vector_store = create_vector_store(client, embeddings)
        else:
            print("Embedding and inserting sample documents...")
            vector_store = ingest_documents(client, embeddings, SAMPLE_DOCUMENTS)
            print("Ingestion completed.")

        metadata_filter = {"topic": args.topic} if args.topic else None
        print(f"\nQuery: {args.query}")

        results = vector_store.similarity_search(
            args.query,
            k=args.k,
            filter=metadata_filter,
        )
        print_results(results)
        return 0

    except Exception as error:
        print(
            "\nSupabase/vector-store operation failed.\n"
            "Check that:\n"
            "1. You ran schema_local_384.sql.\n"
            "2. The table vector dimension is 384.\n"
            "3. SUPABASE_URL and the server-side secret key are correct.\n"
            "4. Your network can reach Supabase.\n"
            f"\nOriginal error: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
