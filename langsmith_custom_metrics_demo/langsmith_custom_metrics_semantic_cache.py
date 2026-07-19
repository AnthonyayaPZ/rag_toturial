#!/usr/bin/env python3
"""
LangSmith custom metrics + semantic LLM cache demonstration.

This annotated version focuses on explaining the responsibility of every class
and the data flow between them.

Overall workflow
----------------
1. A user query enters ``MonitoredCachedLLM.invoke()``.
2. ``SemanticCache.lookup()`` checks for an exact or semantic cache match.
3. On a cache hit, the stored answer is returned without calling the LLM.
4. On a cache miss, ``ChatOpenAI`` generates a new answer.
5. The new query, answer, and query embedding are stored in the cache.
6. LangSmith records the trace and custom feedback metrics.

Install
-------
    uv add langsmith langchain-openai langchain-huggingface \
        sentence-transformers numpy python-dotenv

Required .env values
--------------------
    LANGSMITH_API_KEY=...
    OPENAI_API_KEY=...

Optional .env values
--------------------
    LANGSMITH_PROJECT=semantic-cache-monitoring
    HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
    SEMANTIC_CACHE_THRESHOLD=0.86
    OPENAI_CHAT_MODEL=gpt-4o-mini
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import langsmith as ls
import numpy as np
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langsmith import Client


# Load variables from a local .env file into the process environment.
load_dotenv()

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------

PROJECT_NAME = os.getenv("LANGSMITH_PROJECT", "semantic-cache-monitoring")
EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.86"))


# ---------------------------------------------------------------------------
# Data-transfer classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheEntry:
    """Represent one item permanently stored in the in-memory cache.

    A cache entry contains everything required to reuse a previous LLM answer:

    Attributes
    ----------
    query:
        The original user query that caused the LLM to generate the answer.
    response:
        The LLM answer associated with that query.
    embedding:
        The normalized embedding vector for the original query. It is reused
        during later cosine-similarity comparisons.

    Why use a dataclass?
    --------------------
    ``CacheEntry`` is only a structured data container. ``@dataclass``
    automatically creates its constructor and readable representation.

    Why ``frozen=True``?
    --------------------
    Once a cache entry is created, its values should not be changed in place.
    Replacing an entry explicitly is safer than silently mutating it.
    """

    query: str
    response: str
    embedding: np.ndarray


@dataclass(frozen=True)
class CacheLookup:
    """Describe the result returned by ``SemanticCache.lookup()``.

    This object separates cache-search logic from LLM-call logic. The cache
    returns all information it discovered, while ``MonitoredCachedLLM`` decides
    whether it must call the model.

    Attributes
    ----------
    hit:
        ``True`` when an exact or semantic cache match was accepted.
    match_type:
        One of ``"exact"``, ``"semantic"``, or ``"miss"``.
    similarity:
        Cosine similarity of the best candidate. Exact matches use ``1.0``.
        When the cache is empty, this value is ``0.0``.
    matched_query:
        The cached query with the highest similarity, when one exists.
    response:
        The cached response on a hit; otherwise ``None``.
    query_embedding:
        The embedding of the current query. Returning it prevents the caller
        from embedding the same query again when the lookup misses and the new
        item must be inserted into the cache.
    """

    hit: bool
    match_type: str
    similarity: float
    matched_query: Optional[str]
    response: Optional[str]
    query_embedding: np.ndarray


@dataclass(frozen=True)
class RequestResult:
    """Represent the complete outcome of one user request.

    This is the application-level result returned by ``MonitoredCachedLLM``.
    It contains both the answer and the monitoring fields later sent to
    LangSmith.

    Attributes
    ----------
    query:
        Current user query.
    response:
        Final answer returned to the caller.
    cache_hit:
        Whether the answer came from the cache.
    match_type:
        ``"exact"``, ``"semantic"``, or ``"miss"``.
    similarity:
        Best similarity found during the cache lookup.
    matched_query:
        Cached query that was matched or considered the closest candidate.
    llm_called:
        Whether this request required a new LLM API call.
    latency_ms:
        Total cache/LLM processing time measured in milliseconds.
    """

    query: str
    response: str
    cache_hit: bool
    match_type: str
    similarity: float
    matched_query: Optional[str]
    llm_called: bool
    latency_ms: float


# ---------------------------------------------------------------------------
# Semantic cache implementation
# ---------------------------------------------------------------------------

class SemanticCache:
    """Store and retrieve LLM answers using exact and semantic matching.

    This class has two indexes:

    1. ``_exact_index`` is a dictionary used for fast normalized exact matches.
       For example, ``"What is Python?"`` and ``"  what is python?  "`` share
       the same normalized hash.

    2. ``_entries`` is a list used for semantic matching. The new query vector
       is compared with every cached query vector using cosine similarity.

    Lookup policy
    -------------
    - Exact match: return immediately with similarity ``1.0``.
    - Semantic match: return the best cached response only when its similarity
      is greater than or equal to ``similarity_threshold``.
    - Miss: return the best observed similarity, but no cached response.

    This implementation is intentionally small and easy to understand. Its
    semantic search is O(n), because every cached vector is compared. A large
    production cache should use pgvector, Chroma, Redis Vector Search, or
    another approximate-nearest-neighbor index.
    """

    def __init__(
        self,
        embeddings: HuggingFaceEmbeddings,
        similarity_threshold: float,
    ) -> None:
        """Initialize the cache with an embedding model and acceptance threshold."""

        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")

        self.embeddings = embeddings
        self.threshold = similarity_threshold

        # Sequential collection used during semantic vector comparison.
        self._entries: list[CacheEntry] = []

        # Hash-based index used for fast normalized exact matching.
        self._exact_index: dict[str, CacheEntry] = {}

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalize case and whitespace before exact-match hashing.

        Example:
            ``"  What   is Python? "`` -> ``"what is python?"``
        """

        return " ".join(query.lower().strip().split())

    @classmethod
    def _hash_query(cls, query: str) -> str:
        """Create a deterministic SHA-256 key for a normalized query."""

        normalized = cls._normalize_query(query)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _unit_vector(values: Sequence[float] | np.ndarray) -> np.ndarray:
        """Convert an embedding to a float32 unit vector.

        After normalization, the dot product of two vectors is equal to their
        cosine similarity. This allows the semantic lookup to use the faster
        matrix multiplication expression ``matrix @ query_embedding``.
        """

        vector = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(vector))

        if norm == 0.0:
            raise ValueError("The embedding model returned a zero vector.")

        return vector / norm

    def _embed(self, query: str) -> np.ndarray:
        """Convert one query into a normalized local embedding vector."""

        raw_embedding = self.embeddings.embed_query(query)
        return self._unit_vector(raw_embedding)

    def lookup(self, query: str) -> CacheLookup:
        """Search for an exact match and then a semantic match.

        The method always returns a ``CacheLookup`` object, even on a miss.
        This makes the caller's control flow explicit and also returns the
        current query embedding for possible insertion after an LLM call.
        """

        # Stage 1: O(1) normalized exact lookup.
        exact_entry = self._exact_index.get(self._hash_query(query))

        if exact_entry is not None:
            return CacheLookup(
                hit=True,
                match_type="exact",
                similarity=1.0,
                matched_query=exact_entry.query,
                response=exact_entry.response,
                query_embedding=exact_entry.embedding,
            )

        # Stage 2: create an embedding for semantic comparison.
        query_embedding = self._embed(query)

        # An empty cache cannot have a semantic match.
        if not self._entries:
            return CacheLookup(
                hit=False,
                match_type="miss",
                similarity=0.0,
                matched_query=None,
                response=None,
                query_embedding=query_embedding,
            )

        # Stack all cached vectors into one matrix:
        # shape = [number_of_cached_queries, embedding_dimension].
        matrix = np.vstack([entry.embedding for entry in self._entries])

        # Because all vectors are unit vectors, each dot product is cosine
        # similarity. The result has one score per cached query.
        similarities = matrix @ query_embedding

        best_index = int(np.argmax(similarities))
        best_similarity = float(similarities[best_index])
        best_entry = self._entries[best_index]

        # Accept the cached answer only when the best score reaches the policy
        # threshold. Otherwise, report a miss and allow a new LLM call.
        if best_similarity >= self.threshold:
            return CacheLookup(
                hit=True,
                match_type="semantic",
                similarity=best_similarity,
                matched_query=best_entry.query,
                response=best_entry.response,
                query_embedding=query_embedding,
            )

        return CacheLookup(
            hit=False,
            match_type="miss",
            similarity=best_similarity,
            matched_query=best_entry.query,
            response=None,
            query_embedding=query_embedding,
        )

    def set(
        self,
        query: str,
        response: str,
        query_embedding: np.ndarray,
    ) -> None:
        """Insert or replace one query-response pair in the cache.

        The caller supplies ``query_embedding`` because it was already created
        during lookup. Reusing it avoids an unnecessary second embedding call.
        """

        key = self._hash_query(query)
        old_entry = self._exact_index.get(key)

        # Replace an existing exact entry instead of creating duplicates.
        if old_entry is not None:
            self._entries.remove(old_entry)

        entry = CacheEntry(
            query=query,
            response=response,
            embedding=self._unit_vector(query_embedding),
        )

        self._exact_index[key] = entry
        self._entries.append(entry)


# ---------------------------------------------------------------------------
# LLM wrapper and LangSmith monitoring
# ---------------------------------------------------------------------------

class MonitoredCachedLLM:
    """Combine an LLM, a semantic cache, and LangSmith monitoring.

    Responsibilities
    ----------------
    1. Construct the local embedding model.
    2. Construct the semantic cache.
    3. Construct the OpenAI chat model.
    4. Execute cache-first request handling.
    5. Create a LangSmith trace for every request.
    6. Attach application-specific feedback metrics to that trace.

    This class is the orchestration layer. ``SemanticCache`` knows nothing about
    OpenAI or LangSmith; it only stores and searches query-response entries.
    Separating these responsibilities makes the cache easier to test or replace.
    """

    def __init__(self, langsmith_client: Client) -> None:
        """Initialize LangSmith, the embedding service, cache, and chat model."""

        self.langsmith_client = langsmith_client

        # Free local embedding model used for semantic-cache comparison.
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.cache = SemanticCache(
            embeddings=self.embeddings,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )

        # The paid LLM is called only when the cache lookup misses.
        self.llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)

    def _execute_request(self, query: str) -> RequestResult:
        """Run the cache-first request path without creating LangSmith feedback.

        This method deliberately separates business logic from monitoring logic:
        ``invoke()`` handles tracing, while ``_execute_request()`` determines
        whether the answer comes from the cache or the LLM.
        """

        started = time.perf_counter()
        lookup = self.cache.lookup(query)

        if lookup.hit:
            # Reuse the cached answer and avoid an OpenAI request.
            response = lookup.response or ""
            llm_called = False
        else:
            # Generate a new answer because no acceptable cache match exists.
            llm_response = self.llm.invoke(query)
            response = (
                llm_response.content
                if isinstance(llm_response.content, str)
                else str(llm_response.content)
            )

            # Store the new result so later equivalent queries can reuse it.
            self.cache.set(
                query=query,
                response=response,
                query_embedding=lookup.query_embedding,
            )
            llm_called = True

        latency_ms = (time.perf_counter() - started) * 1000

        return RequestResult(
            query=query,
            response=response,
            cache_hit=lookup.hit,
            match_type=lookup.match_type,
            similarity=lookup.similarity,
            matched_query=lookup.matched_query,
            llm_called=llm_called,
            latency_ms=latency_ms,
        )

    def invoke(self, query: str) -> RequestResult:
        """Process one query and send its trace and custom metrics to LangSmith.

        The ``ls.trace`` context creates a root LangSmith run. The request
        inputs, output, tags, and metadata become visible in the trace UI.

        After the trace closes, ``_log_custom_metrics`` attaches these custom
        feedback keys:

        - ``cache_hit``
        - ``semantic_similarity``
        - ``llm_called``
        - ``exact_cache_hit``
        - ``semantic_cache_hit``
        """

        with ls.trace(
            name="semantic_cache_request",
            run_type="chain",
            inputs={
                "query": query,
                "cache_threshold": SIMILARITY_THRESHOLD,
            },
            tags=["semantic-cache", "custom-metrics"],
            metadata={
                "embedding_model": EMBEDDING_MODEL,
                "chat_model": CHAT_MODEL,
                "cache_threshold": SIMILARITY_THRESHOLD,
            },
        ) as root_run:
            result = self._execute_request(query)

            # These outputs are visible when inspecting the trace in LangSmith.
            root_run.outputs = {
                "response": result.response,
                "cache_hit": result.cache_hit,
                "match_type": result.match_type,
                "semantic_similarity": result.similarity,
                "matched_query": result.matched_query,
                "llm_called": result.llm_called,
                "latency_ms": result.latency_ms,
            }

            # The root run ID is also used as the trace ID for root-level
            # feedback metrics.
            trace_id = root_run.id

        # Attach feedback after the trace has been completed.
        self._log_custom_metrics(trace_id=trace_id, result=result)
        return result

    def _log_custom_metrics(self, trace_id, result: RequestResult) -> None:
        """Attach custom numerical feedback scores to one LangSmith trace.

        LangSmith can aggregate these feedback scores in a dashboard. For a
        binary metric encoded as 0 or 1:

        - average(cache_hit) is the cache-hit rate;
        - average(llm_called) is the LLM-call rate;
        - average(semantic_cache_hit) is the semantic-hit rate.
        """

        metrics = {
            "cache_hit": 1.0 if result.cache_hit else 0.0,
            "semantic_similarity": float(result.similarity),
            "llm_called": 1.0 if result.llm_called else 0.0,
            "exact_cache_hit": 1.0 if result.match_type == "exact" else 0.0,
            "semantic_cache_hit": (
                1.0 if result.match_type == "semantic" else 0.0
            ),
        }

        for metric_name, score in metrics.items():
            self.langsmith_client.create_feedback(
                trace_id=trace_id,
                key=metric_name,
                score=score,
                comment=(
                    f"match_type={result.match_type}; "
                    f"threshold={SIMILARITY_THRESHOLD:.3f}; "
                    f"matched_query={result.matched_query!r}"
                ),
            )


# ---------------------------------------------------------------------------
# LangSmith metric configuration and utility functions
# ---------------------------------------------------------------------------

def configure_feedback_metrics(client: Client) -> None:
    """Optionally define schemas for the custom feedback metrics.

    A feedback configuration tells LangSmith that each metric is continuous and
    lies between 0 and 1. It can also indicate whether a lower score is better.

    This setup step is optional. The script still logs feedback when a config
    already exists or the current account lacks permission to create one.
    """

    configs = [
        ("cache_hit", False),
        ("semantic_similarity", False),
        ("llm_called", True),
        ("exact_cache_hit", False),
        ("semantic_cache_hit", False),
    ]

    for key, lower_is_better in configs:
        try:
            client.create_feedback_config(
                key,
                feedback_config={
                    "type": "continuous",
                    "min": 0,
                    "max": 1,
                },
                is_lower_score_better=lower_is_better,
            )
        except Exception as error:
            print(
                f"Feedback config notice for {key!r}: {error}\n"
                "The script will continue because feedback can still be logged."
            )


def validate_environment() -> None:
    """Fail early when the required API keys are missing."""

    required = ["LANGSMITH_API_KEY", "OPENAI_API_KEY"]
    missing = [name for name in required if not os.getenv(name)]

    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )


def print_result(result: RequestResult) -> None:
    """Print one readable local summary of the request outcome."""

    source = (
        f"CACHE/{result.match_type.upper()}"
        if result.cache_hit
        else "LLM/MISS"
    )

    print(f"[{source}] {result.query}")
    print(f"  similarity: {result.similarity:.3f}")
    print(f"  matched: {result.matched_query!r}")
    print(f"  llm_called: {result.llm_called}")
    print(f"  latency_ms: {result.latency_ms:.1f}")

    preview = result.response.replace("\n", " ")[:100]
    print(f"  answer: {preview}...\n")


def main() -> int:
    """Configure the demo, execute test queries, and flush LangSmith events."""

    validate_environment()

    client = Client()
    configure_feedback_metrics(client)
    cached_llm = MonitoredCachedLLM(langsmith_client=client)

    # The sequence intentionally contains probable semantic matches, an exact
    # duplicate, and an unrelated query so the dashboard receives mixed data.
    queries = [
        "What is pgvector?",
        "Could you explain the pgvector extension?",
        "What is HNSW?",
        "Please explain HNSW in simple terms.",
        "What is pgvector?",  # Expected exact cache hit.
        "How does photosynthesis work?",  # Expected unrelated miss.
    ]

    try:
        # Set the project explicitly for all traces generated inside this block.
        with ls.tracing_context(
            client=client,
            project_name=PROJECT_NAME,
            enabled=True,
        ):
            for query in queries:
                result = cached_llm.invoke(query)
                print_result(result)
    finally:
        # LangSmith may submit traces asynchronously. Flush before the short
        # command-line process exits so pending traces and feedback are sent.
        client.flush()

    print(f"LangSmith project: {PROJECT_NAME}")
    print("Custom feedback metrics were sent to LangSmith.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())