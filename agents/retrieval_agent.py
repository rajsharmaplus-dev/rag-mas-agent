"""
Agent 1: Retrieval Agent
Searches ChromaDB vector store for relevant SEC filing chunks given a user query.
"""

import time
from typing import List, Dict, Any
from pipeline.vector_store import VectorStore
from observability.tracer import log_trace


class RetrievalAgent:
    """
    Retrieval Agent — responsible for semantic search over SEC filings.
    Takes a user query, searches the vector store, and returns
    ranked, annotated document chunks ready for the Synthesis Agent.
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k
        self.agent_name = "retrieval_agent"

    def run(self, query: str, ticker_filter: str = None) -> Dict[str, Any]:
        """
        Execute retrieval for a given user query.

        Args:
            query:         Natural language question from the user
            ticker_filter: Optional ticker symbol to restrict search (e.g. "AAPL")

        Returns:
            Dict with retrieved chunks, metadata, and scores
        """
        start_time = time.time()

        # Optional metadata filter by company ticker
        filter_meta = {"ticker": ticker_filter} if ticker_filter else None

        raw_results = self.vector_store.search(
            query=query,
            n_results=self.top_k,
            filter_metadata=filter_meta,
        )

        # Parse and annotate results
        chunks = self._parse_results(raw_results)

        latency_ms = int((time.time() - start_time) * 1000)

        # Log observability trace
        log_trace({
            "agent": self.agent_name,
            "query": query,
            "ticker_filter": ticker_filter,
            "chunks_retrieved": len(chunks),
            "top_chunk_score": chunks[0]["score"] if chunks else 0,
            "latency_ms": latency_ms,
        })

        return {
            "query": query,
            "chunks": chunks,
            "total_retrieved": len(chunks),
            "latency_ms": latency_ms,
        }

    def _parse_results(self, raw: Dict) -> List[Dict]:
        """Convert raw ChromaDB results into clean chunk dicts."""
        chunks = []
        if not raw or not raw.get("documents"):
            return chunks

        documents = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for doc, meta, dist in zip(documents, metadatas, distances):
            # Convert cosine distance to similarity score
            score = round(1 - dist, 4)
            chunks.append({
                "text": doc,
                "score": score,
                "company": meta.get("company", "Unknown"),
                "ticker": meta.get("ticker", ""),
                "filing_type": meta.get("filing_type", ""),
                "filing_date": meta.get("filing_date", ""),
                "accession": meta.get("accession", ""),
                "chunk_index": meta.get("chunk_index", 0),
            })

        # Sort by score descending
        chunks.sort(key=lambda x: x["score"], reverse=True)
        return chunks

    def format_context(self, chunks: List[Dict]) -> str:
        """Format chunks into a structured context string for the Synthesis Agent."""
        if not chunks:
            return "No relevant documents found."

        lines = []
        for i, chunk in enumerate(chunks, 1):
            lines.append(
                f"[Source {i}] {chunk['company']} | {chunk['filing_type']} | "
                f"Filed: {chunk['filing_date']} | Relevance: {chunk['score']:.2f}\n"
                f"{chunk['text']}\n"
                f"{'─' * 60}"
            )
        return "\n".join(lines)
