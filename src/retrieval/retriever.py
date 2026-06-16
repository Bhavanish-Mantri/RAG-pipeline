from src.embeddings.embedder import get_embedding
from src.vectorstore.qdrant_client import get_qdrant_store
import src.config as config

def retrieve(query: str, limit: int = None, threshold: float = None) -> list[dict]:
    """Retrieve top matching chunks from Qdrant vector database for a given query."""
    if not query.strip():
        return []
        
    # Generate query embedding
    query_vector = get_embedding(query)
    
    # Get vector database store
    qdrant_store = get_qdrant_store()
    
    # Search
    results = qdrant_store.search(
        query_vector=query_vector,
        limit=limit,
        threshold=threshold
    )
    
    return results
