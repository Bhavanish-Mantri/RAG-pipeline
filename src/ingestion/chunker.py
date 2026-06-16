import re
from typing import List, Dict

def clean_text(text: str) -> str:
    """Basic cleaning of text to remove redundant whitespaces, etc."""
    if not text:
        return ""
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """Split text into character-based chunks with overlapping windows, aligned with words."""
    if not text:
        return []
        
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        
        # If we are not at the end of the text, try to align with word boundaries
        if end < text_len:
            # Look back a bit to find a space
            look_back = text[max(start, end - 30):end]
            last_space = look_back.rfind(' ')
            if last_space != -1:
                end = max(start, end - 30) + last_space
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - chunk_overlap
        # Avoid infinite loop if overlap >= size
        if start >= text_len or chunk_size <= chunk_overlap:
            break
            
    return chunks

def create_chunks(text: str, source_name: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Dict]:
    """Process text and output a list of Chunk dicts containing metadata."""
    cleaned = clean_text(text)
    raw_chunks = split_text(cleaned, chunk_size, chunk_overlap)
    
    chunks = []
    for idx, chunk_text in enumerate(raw_chunks):
        chunks.append({
            "id": f"{source_name}_chunk_{idx:03d}",
            "text": chunk_text,
            "source": source_name,
            "chunk_index": idx
        })
    return chunks
