"""
ChromaDB Vector Store Wrapper
Uses a custom embedding function with google.genai to avoid ChromaDB's
hard-coded env var naming conflict (CHROMA_GOOGLE_GENAI_API_KEY).
"""

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from typing import List, Dict, Any
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
COLLECTION_NAME = "sec_filings"


class GoogleGenAIEmbeddingFunction(EmbeddingFunction):
    """
    Custom ChromaDB-compatible embedding function using the google.genai SDK.
    Bypasses ChromaDB's built-in GoogleGenerativeAiEmbeddingFunction which
    requires a different env var (CHROMA_GOOGLE_GENAI_API_KEY).
    """

    def __init__(self, api_key: str, model: str = "gemini-embedding-001"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
            )
            embeddings.append(result.embeddings[0].values)
        return embeddings


class VectorStore:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in your .env file.")

        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.embedding_fn = GoogleGenAIEmbeddingFunction(api_key=api_key)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: List[str], metadatas: List[Dict], ids: List[str]):
        """Add documents with metadata to the vector store in batches."""
        batch_size = 50  # smaller batch to stay within embedding API limits
        for i in range(0, len(documents), batch_size):
            self.collection.add(
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size],
            )

    def search(self, query: str, n_results: int = 5, filter_metadata: Dict = None) -> Dict[str, Any]:
        """Semantic search against the vector store."""
        kwargs = {
            "query_texts": [query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            kwargs["where"] = filter_metadata

        results = self.collection.query(**kwargs)
        return results

    def get_collection_stats(self) -> Dict:
        """Return basic stats about the collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": COLLECTION_NAME,
            "path": CHROMA_PATH,
        }

    def is_populated(self) -> bool:
        return self.collection.count() > 0
