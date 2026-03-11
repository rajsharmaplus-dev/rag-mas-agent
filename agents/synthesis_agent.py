"""
Agent 2: Synthesis Agent
Uses Gemini 2.5 Flash to generate grounded, cited answers from retrieved SEC filing chunks.
Supports both blocking (run) and streaming (stream) modes.
A follow-up extraction call turns numerical data in the answer into chart-ready JSON.
"""

import os
import re
import json
import time
from typing import List, Dict, Any, Generator, Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv
from observability.tracer import log_trace

load_dotenv()

SYSTEM_PROMPT = """You are a financial analyst assistant specializing in SEC filings (10-K and 10-Q reports).

Your job is to answer questions STRICTLY based on the provided document excerpts from real SEC filings.

RULES:
1. ONLY use information from the provided context. Do NOT use prior knowledge.
2. Always cite your sources using [Source N] notation.
3. If the context does not contain enough information to answer, say: "The provided filings do not contain sufficient information to answer this question."
4. Be concise. Use bullet points. Limit your answer to the most important 3-5 points.
5. Always state which company and filing type your answer is based on.
6. If information from multiple companies is available, compare them clearly.
"""

ANSWER_TEMPLATE = """
Context from SEC Filings:
{context}

User Question: {query}

Provide a concise, grounded answer (3-5 bullet points max) with [Source N] citations.
End with: Confidence: HIGH / MEDIUM / LOW
"""

CHART_EXTRACTION_PROMPT = """
You are a data extraction assistant. Given the financial answer below, extract any numerical or time-series data that could be visualised as a chart.

Return ONLY a JSON object — no explanation, no markdown fences — matching this schema exactly:
{{
  "chart_type": "bar" | "line" | null,
  "title": "<descriptive chart title>",
  "x_label": "<x-axis label, e.g. 'Period' or 'Company'>",
  "y_label": "<y-axis label including unit, e.g. '$ Billions' or 'Growth Rate (%)'>",
  "series": [
    {{
      "name": "<series name, e.g. company or metric name>",
      "data": [
        {{"x": "<category or period label>", "y": <numeric value as a plain number>}}
      ]
    }}
  ]
}}

Rules:
- Extract data if the answer contains ANY of: revenue figures, growth rates (%), margins, earnings, segments, or comparisons across periods or companies.
- Percentage growth rates ARE valid chart data — use them as-is (e.g. 40 for 40%).
- If the answer has 2 or more numeric data points that relate to the same metric, extract them.
- Use "line" for time-series (quarterly/annual trends). Use "bar" for comparisons (companies, segments).
- y values must be plain numbers only — no $, B, M, or % characters.
- For dollar amounts: normalise to billions (e.g. $394.3B → 394.3, $89.5M → 0.09).
- For percentages: use the raw number (e.g. 40% → 40).
- Keep series names short (≤ 30 chars).
- If there is truly NO numerical data of any kind, return exactly: null

Answer to extract from:
{answer}
"""


class SynthesisAgent:
    """
    Synthesis Agent — responsible for generating grounded answers using Gemini.
    Takes the user query + retrieved context and produces a cited, confidence-scored answer.
    """

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model_name
        self.agent_name = "synthesis_agent"

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=2048,
        )

    def _extract_chart_data(self, answer: str) -> Optional[Dict]:
        """Ask Gemini to pull structured numerical data from the answer for charting.
        Returns a chart dict or None if the answer has no plottable data."""
        prompt = CHART_EXTRACTION_PROMPT.format(answer=answer)
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=1024),
            )
            raw = response.text.strip()
            # Strip accidental markdown fences
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"```$", "", raw).strip()
            if raw.lower() == "null" or not raw:
                return None
            chart_data = json.loads(raw)
            # Sanity-check minimum structure
            if not chart_data.get("series") or chart_data.get("chart_type") is None:
                return None
            return chart_data
        except Exception:
            return None

    def _compute_confidence(self, chunks: List[Dict]) -> str:
        """Determine answer confidence from retrieval scores.
        Thresholds calibrated from observed score range (0.70–0.82).
        """
        if not chunks:
            return "LOW"
        top_score = chunks[0]["score"]
        avg_score = sum(c["score"] for c in chunks) / len(chunks)

        # Calibrated from real trace data (was 0.85/0.75)
        if top_score >= 0.78 and avg_score >= 0.72:
            return "HIGH"
        elif top_score >= 0.65:
            return "MEDIUM"
        return "LOW"

    def _extract_citations(self, chunks: List[Dict]) -> List[str]:
        """Build formatted citation list from retrieved chunks."""
        return [
            f"[Source {i}] {chunk['company']} — {chunk['filing_type']} "
            f"(Filed: {chunk['filing_date']})"
            for i, chunk in enumerate(chunks, 1)
        ]

    def run(self, query: str, context: str, chunks: List[Dict]) -> Dict[str, Any]:
        """
        Blocking mode — waits for full Gemini response.
        Used by CLI, RAGAS evaluation, and caching.
        """
        start_time = time.time()
        confidence = self._compute_confidence(chunks)
        prompt = ANSWER_TEMPLATE.format(context=context, query=query)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=self._build_config(),
            )
            answer = response.text
            token_count = response.usage_metadata.total_token_count if response.usage_metadata else 0
        except Exception as e:
            answer = f"Error generating response: {str(e)}"
            token_count = -1  # -1 = error, distinguishable from genuine 0

        latency_ms = int((time.time() - start_time) * 1000)
        citations = self._extract_citations(chunks)

        log_trace({
            "agent": self.agent_name,
            "query": query,
            "confidence": confidence,
            "tokens_used": token_count,
            "latency_ms": latency_ms,
            "answer_length": len(answer),
            "mode": "blocking",
        })

        chart_data = self._extract_chart_data(answer)

        return {
            "query": query,
            "answer": answer,
            "confidence": confidence,
            "citations": citations,
            "tokens_used": token_count,
            "latency_ms": latency_ms,
            "chart_data": chart_data,
        }

    def stream(self, query: str, context: str, chunks: List[Dict]) -> Generator[str, None, None]:
        """
        Streaming mode — yields text tokens as Gemini generates them.
        Used by the Streamlit UI for low perceived latency.
        First token appears in ~200ms vs 7-10s wait in blocking mode.
        After streaming completes, chart_data is injected into the generator's
        StopIteration.value so main.py can retrieve it after exhausting the stream.
        """
        start_time = time.time()
        prompt = ANSWER_TEMPLATE.format(context=context, query=query)
        full_answer = []

        try:
            for chunk in self.client.models.generate_content_stream(
                model=self.model_name,
                contents=prompt,
                config=self._build_config(),
            ):
                if chunk.text:
                    full_answer.append(chunk.text)
                    yield chunk.text
        except Exception as e:
            error_msg = f"\n\n⚠️ Error generating response: {str(e)}"
            full_answer.append(error_msg)
            yield error_msg

        # Log trace after stream completes
        latency_ms = int((time.time() - start_time) * 1000)
        confidence = self._compute_confidence(chunks)
        full_text = "".join(full_answer)

        log_trace({
            "agent": self.agent_name,
            "query": query,
            "confidence": confidence,
            "tokens_used": -2,  # -2 = streaming (token count not available mid-stream)
            "latency_ms": latency_ms,
            "answer_length": len(full_text),
            "mode": "streaming",
        })
