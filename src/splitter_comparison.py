import os
import re
import textwrap
from collections import OrderedDict
from typing import List

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


FICTIONAL_DOCUMENT = """
[Fictional sample document: not real release notes.]

ChatGPT 5.6 Release Notes. ChatGPT 5.6 introduces a revised reasoning controller for long multi-step tasks.
The model is designed to keep track of intermediate assumptions, detect contradictions earlier, and produce more stable
answers during complex planning. The update also improves code editing behavior, especially when the user asks for
small targeted changes instead of a full rewrite. Developers can expect fewer unnecessary edits and clearer summaries
of what changed.

ChatGPT 5.6 Model Behavior. The release also improves instruction following in technical workflows. When a user asks
for a concise answer, the model should avoid over-explaining. When a user asks for a tutorial, the model should slow
down and explain terminology. The context window is used more selectively, so retrieved evidence can be quoted or
summarized without overwhelming the final answer.

ChatGPT Live Release. ChatGPT Live is a real-time conversation mode focused on natural voice interaction. In this
fictional release note, Live supports smoother turn-taking, faster interruption handling, and better recovery when
background noise appears. The goal is to make the assistant feel less like a command box and more like a conversation
partner during spoken learning sessions.

ChatGPT Live Multimodal Interaction. Live can combine voice with visual context. For example, a user may point the
camera at a diagram, ask what each component means, and continue the discussion without restarting the session.
The assistant should keep the visual reference active while still responding naturally in speech.

Enterprise Deployment Notes. Workspace administrators can configure data-retention policies, audit logs, and access
controls for both ChatGPT 5.6 and ChatGPT Live. Enterprise teams may choose which features are enabled for different
groups, such as engineering, customer support, and teaching staff. These controls are important when a company wants
strong governance around internal documents.

Developer API Notes. The fictional API update adds a unified response endpoint for text, voice, and tool use.
Developers can stream intermediate events, inspect retrieval traces, and attach structured metadata to each request.
Migration from older SDKs should be simple, but production teams should still test latency, cost, and safety behavior
before rollout.
""".strip()


TOPIC_KEYWORDS = OrderedDict(
    {
        "ChatGPT 5.6": ["5.6", "reasoning", "controller", "code editing", "context window"],
        "ChatGPT Live": ["live", "voice", "spoken", "camera", "visual", "multimodal"],
        "Enterprise": ["enterprise", "workspace", "administrators", "audit", "governance"],
        "API": ["api", "endpoint", "sdk", "stream", "metadata"],
    }
)


def detect_topics(chunk: str) -> List[str]:
    chunk_lower = chunk.lower()
    return [
        topic
        for topic, keywords in TOPIC_KEYWORDS.items()
        if any(keyword.lower() in chunk_lower for keyword in keywords)
    ]


def topic_mixing_summary(chunks: List[str]) -> str:
    mixed = sum(1 for chunk in chunks if len(detect_topics(chunk)) > 1)
    return "None" if mixed == 0 else f"{mixed}/{len(chunks)} chunks"


def avg_size(chunks: List[str]) -> int:
    return round(sum(len(chunk) for chunk in chunks) / len(chunks))


def print_comparison(recursive_chunks: List[str], semantic_chunks: List[str]) -> None:
    print("=" * 86)
    print("COMPARISON SUMMARY")
    print("=" * 86)
    print(f"{'Method':<36}{'Chunks':>8}{'Avg Size':>14}{'Topic Mixing':>20}")
    print("-" * 86)
    print(
        f"{'Recursive (fixed-size)':<36}"
        f"{len(recursive_chunks):>8}"
        f"{avg_size(recursive_chunks):>14}"
        f"{topic_mixing_summary(recursive_chunks):>20}"
    )
    print(
        f"{'Semantic (meaning-based)':<36}"
        f"{len(semantic_chunks):>8}"
        f"{avg_size(semantic_chunks):>14}"
        f"{topic_mixing_summary(semantic_chunks):>20}"
    )
    print()
    print(
        "Key insight: Recursive splitting uses fixed character limits. Semantic splitting "
        "uses local embedding similarity to find more natural topic boundaries."
    )


def print_chunks(title: str, chunks: List[str]) -> None:
    print("\n" + "=" * 86)
    print(title)
    print("=" * 86)

    for i, chunk in enumerate(chunks, start=1):
        topics = detect_topics(chunk)
        topic_text = ", ".join(topics) if topics else "Unknown"
        print(f"\n--- Chunk {i} | {len(chunk)} chars | Topics: {topic_text} ---")
        print(textwrap.fill(re.sub(r"\s+", " ", chunk), width=100))


def main() -> None:
    model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Using local Hugging Face embedding model: {model_name}\n")

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=520,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    semantic_splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=75,
    )

    recursive_chunks = recursive_splitter.split_text(FICTIONAL_DOCUMENT)
    semantic_chunks = [
        doc.page_content
        for doc in semantic_splitter.create_documents([FICTIONAL_DOCUMENT])
    ]

    print_comparison(recursive_chunks, semantic_chunks)
    print_chunks("RECURSIVE SPLITTER OUTPUT", recursive_chunks)
    print_chunks("SEMANTIC SPLITTER OUTPUT", semantic_chunks)


if __name__ == "__main__":
    main()