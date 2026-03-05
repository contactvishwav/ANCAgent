"""
knowledge_base.py
=================
Builds and queries a semantic search index over WHO ANC Guidelines.

Architecture:
- WHO guidelines are stored as structured JSON passages in knowledge/who_anc_guidelines.json
- At app startup, each passage is embedded using OpenAI text-embedding-3-large
- Embeddings are stored in an in-memory ChromaDB collection (no external service required)
- At query time, the user's question is embedded and the top-k most semantically
  similar passages are returned and injected into the LLM's context

Privacy note: Only the query text is ever sent to OpenAI at runtime.
The WHO guideline content (the knowledge base) is embedded once at startup.
No user health data is stored or transmitted to external services.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import chromadb
from openai import OpenAI

# Module-level logger for structured logging
logger = logging.getLogger(__name__)

# ── Clients (initialized once at module load) ──────────────────────────────────
openai_client = OpenAI()          # Uses OPENAI_API_KEY from environment
chroma_client = chromadb.Client() # In-memory ChromaDB — no server, no persistence needed

# The ChromaDB collection is set when build_index() is called at startup
_collection = None

# Path to the WHO guidelines JSON file
GUIDELINES_PATH = Path(__file__).parent / "knowledge" / "who_anc_guidelines.json"

# OpenAI embedding model — highest quality, cost is negligible for ~40 passages
EMBEDDING_MODEL = "text-embedding-3-large"

# How many guideline passages to retrieve per query
DEFAULT_TOP_K = 3


def _get_embedding(text: str) -> list[float]:
    """
    Calls OpenAI to generate a vector embedding for a single text string.

    Args:
        text: The text to embed (either a guideline passage or a user query)

    Returns:
        A list of floats representing the embedding vector
    """
    response = openai_client.embeddings.create(
        input=text,
        model=EMBEDDING_MODEL
    )
    return response.data[0].embedding


def build_index() -> int:
    """
    Loads WHO guidelines from JSON, embeds each passage, and stores them
    in a ChromaDB in-memory collection. Called ONCE at app startup.

    Returns:
        The number of guideline passages indexed

    Raises:
        FileNotFoundError: If the guidelines JSON file does not exist
        Exception: If OpenAI embedding calls fail
    """
    global _collection

    # Load guidelines from JSON
    if not GUIDELINES_PATH.exists():
        raise FileNotFoundError(
            f"WHO guidelines file not found at {GUIDELINES_PATH}. "
            "Ensure knowledge/who_anc_guidelines.json exists."
        )

    guidelines = json.loads(GUIDELINES_PATH.read_text(encoding="utf-8"))
    logger.info(f"Loaded {len(guidelines)} WHO ANC guideline passages")

    # Create a fresh ChromaDB collection with cosine similarity
    # (cosine similarity is standard for semantic text search)
    _collection = chroma_client.get_or_create_collection(
        name="anc_guidelines",
        metadata={"hnsw:space": "cosine"}
    )

    # If already populated (e.g. Streamlit rerun), skip re-embedding
    if _collection.count() == len(guidelines):
        logger.info(f"Knowledge base already indexed ({len(guidelines)} passages). Skipping.")
        return len(guidelines)

    # Embed passages in batches of 20 to stay within API rate limits
    batch_size = 20
    all_embeddings = []

    for i in range(0, len(guidelines), batch_size):
        batch = guidelines[i : i + batch_size]
        batch_texts = [g["text"] for g in batch]

        # Single API call per batch
        response = openai_client.embeddings.create(
            input=batch_texts,
            model=EMBEDDING_MODEL
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

        logger.info(
            f"Embedded batch {i // batch_size + 1}/"
            f"{(len(guidelines) + batch_size - 1) // batch_size}"
        )

    # Store all passages with their embeddings and metadata in ChromaDB
    _collection.add(
        embeddings=all_embeddings,
        documents=[g["text"] for g in guidelines],
        metadatas=[
            {
                "topic": g["topic"],
                "subtopic": g["subtopic"],
                "source": g["source"],
                "gestational_relevance": g["gestational_relevance"],
                "urgency_level": g["urgency_level"],
                # Store tags as a comma-separated string (ChromaDB metadata requirement)
                "tags": ",".join(g.get("tags", []))
            }
            for g in guidelines
        ],
        ids=[g["id"] for g in guidelines]
    )

    logger.info(f"Successfully indexed {len(guidelines)} passages into ChromaDB")
    return len(guidelines)


def retrieve(
    query: str,
    gestational_weeks: Optional[int] = None,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """
    Performs semantic search over WHO guidelines to find passages most
    relevant to the user's query.

    The user's question is embedded (via OpenAI) and compared against all
    stored passage embeddings using cosine similarity. Optionally filters
    results to passages relevant to the user's current gestational stage.

    Args:
        query: The user's question text
        gestational_weeks: User's current gestational age in weeks (optional).
                          Used to prioritise trimester-relevant passages.
        top_k: Number of passages to return (default 3)

    Returns:
        List of dicts, each containing:
          - text: The guideline passage content
          - source: WHO recommendation citation
          - topic: The topic category
          - urgency_level: informational / action_required / emergency
    """
    if _collection is None:
        raise RuntimeError(
            "Knowledge base not initialized. Call build_index() first."
        )

    # Embed the user's question using the same model as the index
    query_embedding = _get_embedding(query)

    # Determine which gestational stages are relevant for filtering
    # We always include "all_trimesters" entries regardless of the current stage
    where_filter = None
    if gestational_weeks is not None:
        if gestational_weeks <= 13:
            current_trimester = "first_trimester"
        elif gestational_weeks <= 26:
            current_trimester = "second_trimester"
        else:
            current_trimester = "third_trimester"

        # Include both current-trimester-specific and all-trimester passages
        where_filter = {
            "$or": [
                {"gestational_relevance": {"$eq": current_trimester}},
                {"gestational_relevance": {"$eq": "all_trimesters"}}
            ]
        }

    # Query ChromaDB for the most semantically similar passages
    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, _collection.count()),
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Format results for injection into the LLM prompt
    passages = []
    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        passages.append({
            "text": doc,
            "source": meta["source"],
            "topic": meta["topic"],
            "urgency_level": meta["urgency_level"],
            # Convert cosine distance to similarity score (0-1, higher is better)
            "similarity_score": round(1 - distance, 3)
        })

    logger.debug(
        f"Retrieved {len(passages)} passages for query: '{query[:60]}...' "
        f"(top similarity: {passages[0]['similarity_score'] if passages else 'N/A'})"
    )

    return passages


def get_passage_count() -> int:
    """Returns the number of passages currently indexed. Used for UI display."""
    if _collection is None:
        return 0
    return _collection.count()
