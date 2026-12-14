import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict
import config

class ACMGRAGRetriever:
    """Поиск релевантных фрагментов руководств ACMG/AMP."""

    def __init__(self,
                 collection_name: str = "acmg_guidelines",
                 persist_dir: str = config.config.rag.CHROMA_PERSIST_DIR):
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.config.rag.EMBEDDING_MODEL
        )
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def ingest(self, documents: List[Dict]):
        """Ингестия чанков руководств в векторную БД."""
        self.collection.add(
            ids=[d["id"] for d in documents],
            documents=[d["text"] for d in documents],
            metadatas=[d.get("metadata", {}) for d in documents]
        )

    def retrieve(self, query: str, top_k: int = config.config.rag.TOP_K) -> List[Dict]:
        """
        Семантический поиск: максимизация косинусного сходства
        между вектором запроса и векторами документов.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        return [
            {"text": doc, "metadata": meta, "score": 1 - dist}
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ]
