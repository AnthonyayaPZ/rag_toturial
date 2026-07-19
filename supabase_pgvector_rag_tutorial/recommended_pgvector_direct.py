#!/usr/bin/env python3
"""Direct Supabase Postgres + LangChain PGVectorStore example.

This is the newer Python-oriented approach. It connects to the PostgreSQL
database directly instead of using the Supabase Data API and match_documents RPC.

Required environment variable:
    SUPABASE_DB_URL=postgresql+psycopg://.../postgres?sslmode=require
"""

from __future__ import annotations

import os
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore


VECTOR_SIZE = 384


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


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


def main() -> int:
    load_dotenv()

    try:
        connection_string = required_env("SUPABASE_DB_URL")
    except RuntimeError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    table_name = os.getenv("PGVECTOR_TABLE", "langchain_documents")
    embeddings = create_embeddings()

    try:
        engine = PGEngine.from_connection_string(url=connection_string)

        # Run this once for a new table. If the table already exists, the
        # integration may report that it exists; in that case comment out the
        # next block on later runs.
        try:
            engine.init_vectorstore_table(
                table_name=table_name,
                vector_size=VECTOR_SIZE,
            )
            print(f"Created vector table: {table_name}")
        except Exception as setup_error:
            print(
                f"Table setup notice: {setup_error}\n"
                "Continuing in case the table already exists."
            )

        store = PGVectorStore.create_sync(
            engine=engine,
            table_name=table_name,
            embedding_service=embeddings,
        )

        docs = [
            Document(
                id=str(uuid.uuid4()),
                page_content=(
                    "Supabase provides a managed PostgreSQL database that can "
                    "use pgvector for embedding storage and semantic search."
                ),
                metadata={"topic": "supabase"},
            ),
            Document(
                id=str(uuid.uuid4()),
                page_content=(
                    "LangChain can use PostgreSQL as a vector store through the "
                    "dedicated langchain-postgres integration."
                ),
                metadata={"topic": "langchain"},
            ),
            Document(
                id=str(uuid.uuid4()),
                page_content=(
                    "The same embedding model and vector dimension must be used "
                    "for document indexing and query retrieval."
                ),
                metadata={"topic": "embeddings"},
            ),
        ]

        store.add_documents(docs)
        query = "How can LangChain search embeddings stored in Supabase?"
        results = store.similarity_search(query, k=3)

        print(f"\nQuery: {query}")
        for index, document in enumerate(results, start=1):
            print(f"\n[{index}] {document.page_content}")
            print(f"    metadata={document.metadata}")

        return 0

    except Exception as error:
        print(
            "\nDirect PostgreSQL example failed.\n"
            "Check the database URL, SSL settings, password URL-encoding, "
            "network access, and whether pgvector is enabled.\n"
            f"\nOriginal error: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
