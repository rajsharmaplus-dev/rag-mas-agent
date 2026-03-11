"""
Main Orchestrator
Wires together the Retrieval Agent and Synthesis Agent.
"""

import sys
import argparse
from pipeline.vector_store import VectorStore
from pipeline.ingestion import ingest_all_companies
from agents.retrieval_agent import RetrievalAgent
from agents.synthesis_agent import SynthesisAgent


class RAGPipeline:
    """
    Orchestrates the 2-agent RAG pipeline:
      1. RetrievalAgent  → semantic search over SEC filings
      2. SynthesisAgent  → Gemini-powered grounded answer generation
    """

    def __init__(self):
        self.vector_store = VectorStore()
        self.retrieval_agent = RetrievalAgent(self.vector_store, top_k=5)
        self.synthesis_agent = SynthesisAgent()

    def ensure_data_loaded(self):
        """Ingest filings if the vector store is empty."""
        if not self.vector_store.is_populated():
            print("📦 Vector store is empty. Starting ingestion...")
            ingest_all_companies(self.vector_store)
        else:
            stats = self.vector_store.get_collection_stats()
            print(f"✅ Vector store ready: {stats['total_chunks']} chunks loaded.")

    def query(self, question: str, ticker: str = None) -> dict:
        """
        Blocking mode — waits for full Gemini response.
        Used by CLI, evaluation, and cached UI results.
        """
        print(f"\n🔍 [Agent 1] Retrieving context for: {question}")
        retrieval_result = self.retrieval_agent.run(question, ticker_filter=ticker)
        context = self.retrieval_agent.format_context(retrieval_result["chunks"])

        print(f"💡 [Agent 2] Synthesizing answer with {retrieval_result['total_retrieved']} chunks...")
        synthesis_result = self.synthesis_agent.run(
            query=question,
            context=context,
            chunks=retrieval_result["chunks"],
        )

        return {
            "question": question,
            "answer": synthesis_result["answer"],
            "confidence": synthesis_result["confidence"],
            "citations": synthesis_result["citations"],
            "chunks": retrieval_result["chunks"],
            "retrieval_latency_ms": retrieval_result["latency_ms"],
            "synthesis_latency_ms": synthesis_result["latency_ms"],
            "total_latency_ms": retrieval_result["latency_ms"] + synthesis_result["latency_ms"],
            "tokens_used": synthesis_result["tokens_used"],
            "chart_data": synthesis_result.get("chart_data"),
        }

    def stream_query(self, question: str, ticker: str = None) -> dict:
        """
        Streaming mode — retrieval runs first (blocking, fast ~0.5s),
        then returns metadata + a token generator for the UI to stream.

        Returns a dict with:
          - All retrieval metadata (confidence, citations, chunks) available immediately
          - 'token_stream': generator that yields text as Gemini produces it
          - 'get_chart_data': callable that returns chart_data after stream is exhausted
        """
        retrieval_result = self.retrieval_agent.run(question, ticker_filter=ticker)
        context = self.retrieval_agent.format_context(retrieval_result["chunks"])
        chunks = retrieval_result["chunks"]

        # Compute confidence upfront so the badge shows before streaming starts
        confidence = self.synthesis_agent._compute_confidence(chunks)
        citations = self.synthesis_agent._extract_citations(chunks)

        # Clear any previous chart data before streaming
        self.synthesis_agent._last_chart_data = None

        token_stream = self.synthesis_agent.stream(
            query=question,
            context=context,
            chunks=chunks,
        )

        # Expose a callable so the UI can retrieve chart_data after the stream completes
        def get_chart_data():
            return getattr(self.synthesis_agent, "_last_chart_data", None)

        return {
            "question": question,
            "confidence": confidence,
            "citations": citations,
            "chunks": chunks,
            "retrieval_latency_ms": retrieval_result["latency_ms"],
            "token_stream": token_stream,   # caller iterates this with st.write_stream()
            "get_chart_data": get_chart_data,
        }

    def pipeline_fn_for_eval(self, question: str) -> dict:
        """Adapter for RAGAS evaluation runner."""
        result = self.query(question)
        return {
            "answer": result["answer"],
            "contexts": [c["text"] for c in result["chunks"]],
        }


def main():
    parser = argparse.ArgumentParser(description="SEC EDGAR RAG Pipeline CLI")
    parser.add_argument("--query", type=str, help="Question to ask")
    parser.add_argument("--ticker", type=str, default=None, help="Filter by ticker (e.g. AAPL)")
    parser.add_argument("--ingest", action="store_true", help="Force re-ingest all filings")
    parser.add_argument("--eval", action="store_true", help="Run RAGAS evaluation")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.ingest:
        ingest_all_companies(pipeline.vector_store)
        return

    pipeline.ensure_data_loaded()

    if args.eval:
        from evaluation.run_eval import run_evaluation
        run_evaluation(pipeline.pipeline_fn_for_eval)
        return

    if args.query:
        result = pipeline.query(args.query, ticker=args.ticker)
        print("\n" + "=" * 70)
        print(f"ANSWER [{result['confidence']} confidence]:")
        print("=" * 70)
        print(result["answer"])
        print("\n📄 CITATIONS:")
        for c in result["citations"]:
            print(f"  {c}")
        print(f"\n⏱  Total latency: {result['total_latency_ms']}ms | Tokens: {result['tokens_used']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
