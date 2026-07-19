-- Supabase + pgvector schema for:
-- OpenAI text-embedding-3-small at its default dimension
-- Embedding dimension: 1536

create extension if not exists vector
with schema extensions;

create table if not exists public.documents (
    id bigserial primary key,
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    embedding extensions.vector(1536) not null
);

create index if not exists documents_embedding_hnsw_idx
on public.documents
using hnsw (embedding extensions.vector_cosine_ops);

create or replace function public.match_documents(
    query_embedding extensions.vector(1536),
    match_count integer default 4,
    filter jsonb default '{}'::jsonb
)
returns table (
    id bigint,
    content text,
    metadata jsonb,
    similarity double precision
)
language plpgsql
stable
as $$
#variable_conflict use_column
begin
    return query
    select
        documents.id,
        documents.content,
        documents.metadata,
        1 - (documents.embedding <=> query_embedding) as similarity
    from public.documents
    where documents.metadata @> filter
    order by documents.embedding <=> query_embedding
    limit match_count;
end;
$$;
