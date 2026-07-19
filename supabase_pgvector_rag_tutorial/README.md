# Supabase + pgvector RAG tutorial bundle

This bundle reconstructs the **“Supabase and PGVector – Set up and Introduction”**
section of the freeCodeCamp production-RAG course.

It is not a verbatim extraction of the video. It is a clean, runnable reconstruction
based on the workflow shown in the course and the current Supabase/LangChain APIs.

## Which example should I use?

### A. `tutorial_style_supabase.py`
Closest to the video-style workflow:

1. Supabase hosts PostgreSQL.
2. The `vector` extension stores embeddings.
3. A Postgres RPC function called `match_documents` performs cosine search.
4. LangChain's `SupabaseVectorStore` inserts and retrieves documents through the
   Supabase Data API.

This version uses a free local Hugging Face embedding model by default:
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).

### B. `recommended_pgvector_direct.py`
A more current production-oriented alternative:

1. Connect directly to the Supabase Postgres database.
2. Use the dedicated `langchain-postgres` package.
3. Let `PGVectorStore` create/manage the vector table.

This avoids the older community `SupabaseVectorStore` integration and does not
require the `match_documents` RPC function.

## A. Tutorial-style setup

### 1. Create a Supabase project

Create a project in the Supabase dashboard.

For the tutorial-style example, copy:

- Project URL
- Secret/service-role key

**Never expose the secret/service-role key in browser or mobile code.**
Use it only in a trusted backend or local script.

### 2. Create the pgvector schema

Open **SQL Editor** in Supabase and run:

- `schema_local_384.sql` for the default local embedding model.
- `schema_openai_1536.sql` if you intentionally switch to
  OpenAI `text-embedding-3-small`.

The vector dimension in SQL must exactly match the embedding model output.

### 3. Install dependencies with uv

```bash
uv add langchain-community langchain-huggingface sentence-transformers \
  supabase python-dotenv
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Fill in the Supabase values.

### 5. Run

```bash
uv run python tutorial_style_supabase.py
```

To run another search without inserting the sample rows again:

```bash
uv run python tutorial_style_supabase.py --skip-ingest \
  --query "How does pgvector support RAG?"
```

## B. Direct Postgres setup — recommended for new Python projects

### 1. Copy the database connection string

In Supabase, open **Connect** and copy a Postgres connection string. Prefer the
session pooler or direct connection that is reachable from your network.

Convert the scheme to the SQLAlchemy psycopg form:

```text
postgresql+psycopg://USER:PASSWORD@HOST:PORT/postgres?sslmode=require
```

If the password contains characters such as `@`, `/`, `:` or `#`, URL-encode it.

### 2. Install dependencies

```bash
uv add langchain-postgres langchain-huggingface sentence-transformers \
  "psycopg[binary]" python-dotenv
```

### 3. Set `SUPABASE_DB_URL` in `.env`

Then run:

```bash
uv run python recommended_pgvector_direct.py
```

## What happens internally?

### Ingestion

```text
documents
→ local embedding model
→ 384-dimensional vectors
→ Supabase PostgreSQL / pgvector
```

### Retrieval

```text
question
→ same embedding model
→ query vector
→ cosine nearest-neighbor search
→ top-k textual documents
```

The LLM receives the retrieved **text**, not the pgvector values.

## Important notes

- Use the same embedding model for both indexing and querying.
- Changing from 384 dimensions to 1536 dimensions requires a different vector
  column/table or rebuilding the table.
- Re-running ingestion inserts duplicate sample rows in the tutorial-style
  example. Use `--skip-ingest` after the first successful run.
- HNSW is included in the SQL schema as an optional approximate-nearest-neighbor
  index for faster search as the table grows.
