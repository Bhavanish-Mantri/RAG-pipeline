from typing import List
from fastembed import TextEmbedding

class FastEmbedder:
    _instance = None
    
    def __new__(cls, model_name: str = "BAAI/bge-small-en-v1.5"):
        if cls._instance is None:
            cls._instance = super(FastEmbedder, cls).__new__(cls)
            # Lazy initialize the model
            cls._instance.model = TextEmbedding(model_name=model_name)
            cls._instance.model_name = model_name
        return cls._instance

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text chunk."""
        embedding_iterator = self.model.embed([text])
        return list(next(embedding_iterator))

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of text chunks in batch."""
        if not texts:
            return []
        embedding_iterator = self.model.embed(texts)
        return [list(emb) for emb in embedding_iterator]

    def get_embedding_dimension(self) -> int:
        """Return the vector size of the model. BGE-small is 384."""
        dummy_emb = self.embed_text("dummy")
        return len(dummy_emb)

# Helper functions for ease of use
_embedder = None

def get_embedder() -> FastEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = FastEmbedder()
    return _embedder

def get_embedding(text: str) -> List[float]:
    return get_embedder().embed_text(text)

def get_embeddings(texts: List[str]) -> List[List[float]]:
    return get_embedder().embed_batch(texts)
