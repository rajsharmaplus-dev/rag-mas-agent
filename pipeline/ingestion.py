"""
SEC EDGAR Ingestion Pipeline
Fetches 10-K and 10-Q filings for target companies and ingests into ChromaDB.
"""

import os
import re
import time
import requests
from bs4 import BeautifulSoup
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

# Target companies: Tech sector
TARGET_COMPANIES = [
    {"name": "Apple Inc.", "ticker": "AAPL", "cik": "0000320193"},
    {"name": "Microsoft Corporation", "ticker": "MSFT", "cik": "0000789019"},
    {"name": "Alphabet Inc.", "ticker": "GOOGL", "cik": "0001652044"},
    {"name": "Amazon.com Inc.", "ticker": "AMZN", "cik": "0001018724"},
    {"name": "NVIDIA Corporation", "ticker": "NVDA", "cik": "0001045810"},
]

FILING_TYPES = ["10-K", "10-Q"]
EDGAR_BASE = "https://www.sec.gov"
EDGAR_SEARCH = "https://efts.sec.gov/LATEST/search-index"
HEADERS = {"User-Agent": "RAG-Pipeline research@example.com"}

CHUNK_SIZE = 512       # tokens approx (chars / 4)
CHUNK_OVERLAP = 50


def fetch_recent_filings(cik: str, filing_type: str, count: int = 1) -> List[Dict]:
    """Fetch recent filing index pages for a given CIK and type."""
    url = (
        f"https://data.sec.gov/submissions/CIK{cik}.json"
    )
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    filings = data.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    accession_numbers = filings.get("accessionNumber", [])
    filing_dates = filings.get("filingDate", [])
    primary_docs = filings.get("primaryDocument", [])

    results = []
    for i, form in enumerate(forms):
        if form == filing_type and len(results) < count:
            accession = accession_numbers[i].replace("-", "")
            results.append({
                "form": form,
                "accession": accession_numbers[i],
                "date": filing_dates[i],
                "primary_doc": primary_docs[i],
                "index_url": f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{accession}/{primary_docs[i]}"
            })
    return results


def fetch_filing_text(url: str) -> str:
    """Download and extract plain text from a filing document."""
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "")

    if "html" in content_type or url.endswith(".htm") or url.endswith(".html"):
        soup = BeautifulSoup(resp.text, "lxml")
        # Remove script/style tags
        for tag in soup(["script", "style", "table"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
    else:
        text = resp.text

    # Clean up excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def chunk_text(text: str, chunk_chars: int = CHUNK_SIZE * 4, overlap_chars: int = CHUNK_OVERLAP * 4) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_chars
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_chars - overlap_chars
    return chunks


def ingest_all_companies(vector_store) -> int:
    """
    Main ingestion function. Fetches filings for all target companies,
    chunks the text, and adds to vector store.
    Returns total number of chunks ingested.
    """
    total_chunks = 0

    for company in TARGET_COMPANIES:
        print(f"\n📥 Ingesting: {company['name']} ({company['ticker']})")

        for filing_type in FILING_TYPES:
            print(f"  → Fetching {filing_type}...")
            try:
                filings = fetch_recent_filings(company["cik"], filing_type, count=1)
                if not filings:
                    print(f"  ⚠️  No {filing_type} found for {company['ticker']}")
                    continue

                filing = filings[0]
                text = fetch_filing_text(filing["index_url"])
                chunks = chunk_text(text)

                documents = []
                metadatas = []
                ids = []

                for i, chunk in enumerate(chunks):
                    doc_id = f"{company['ticker']}_{filing_type.replace('-','')}_{filing['date']}_{i}"
                    documents.append(chunk)
                    metadatas.append({
                        "company": company["name"],
                        "ticker": company["ticker"],
                        "filing_type": filing_type,
                        "filing_date": filing["date"],
                        "accession": filing["accession"],
                        "chunk_index": i,
                    })
                    ids.append(doc_id)

                vector_store.add_documents(documents, metadatas, ids)
                total_chunks += len(chunks)
                print(f"  ✅ {len(chunks)} chunks ingested for {company['ticker']} {filing_type} ({filing['date']})")

                # Polite delay to respect SEC rate limits
                time.sleep(0.5)

            except Exception as e:
                print(f"  ❌ Error ingesting {company['ticker']} {filing_type}: {e}")

    print(f"\n🎉 Ingestion complete. Total chunks: {total_chunks}")
    return total_chunks
