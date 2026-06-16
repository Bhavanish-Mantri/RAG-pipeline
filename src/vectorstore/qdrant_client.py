import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from src.embeddings.embedder import get_embedder
import src.config as config

class QdrantStore:
    def __init__(self):
        self.client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        self.collection_name = config.COLLECTION_NAME

    def init_collection(self, force_recreate: bool = False):
        """Create the collection if it doesn't exist, or recreate it if forced."""
        embedder = get_embedder()
        dimension = embedder.get_embedding_dimension()

        # Check if collection exists
        exists = self.client.collection_exists(collection_name=self.collection_name)
        
        if exists and force_recreate:
            self.client.delete_collection(collection_name=self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )
            print(f"Collection '{self.collection_name}' created successfully with dimension {dimension}.")
        else:
            print(f"Collection '{self.collection_name}' already exists.")

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Upsert a list of chunks and their corresponding embeddings into Qdrant."""
        if not chunks or not embeddings:
            return

        points = []
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get("id")
            if not chunk_id:
                chunk_id = str(uuid.uuid4())
            elif isinstance(chunk_id, int):
                pass
            else:
                try:
                    uuid.UUID(str(chunk_id))
                    chunk_id = str(chunk_id)
                except ValueError:
                    # Create a deterministic UUID from the custom string ID
                    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(chunk_id)))

            payload = {
                "text": chunk.get("text", ""),
                "source": chunk.get("source", "unknown"),
                "chunk_index": chunk.get("chunk_index", 0),
                "metadata": chunk.get("metadata", {})
            }

            points.append(PointStruct(
                id=chunk_id,
                vector=embeddings[i],
                payload=payload
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"Successfully upserted {len(points)} points into Qdrant collection '{self.collection_name}'.")

    def search(self, query_vector: List[float], limit: int = None, threshold: float = None) -> List[Dict[str, Any]]:
        """Search Qdrant for similar vectors and return results."""
        if limit is None:
            limit = config.TOP_K
        if threshold is None:
            threshold = config.SIMILARITY_THRESHOLD

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            score_threshold=threshold
        )

        search_results = []
        for result in results.points:
            search_results.append({
                "score": result.score,
                "text": result.payload.get("text", ""),
                "source": result.payload.get("source", "unknown"),
                "chunk_index": result.payload.get("chunk_index", 0),
                "metadata": result.payload.get("metadata", {})
            })
        return search_results

# Helper for singleton client
_qdrant_store = None

def get_qdrant_store() -> QdrantStore:
    global _qdrant_store
    if _qdrant_store is None:
        _qdrant_store = QdrantStore()
    return _qdrant_store
