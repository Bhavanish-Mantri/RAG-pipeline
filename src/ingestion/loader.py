import os
import json
from pathlib import Path
from pypdf import PdfReader
from src.ingestion.chunker import create_chunks
from src.embeddings.embedder import get_embeddings
from src.vectorstore.qdrant_client import get_qdrant_store
import src.config as config

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF {pdf_path.name}: {e}")
        return ""

def extract_text_from_text_file(file_path: Path) -> str:
    """Extract text from TXT or MD file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading file {file_path.name}: {e}")
        return ""

def load_document(file_path: Path) -> str:
    """Load and extract text from a file based on its extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    elif suffix in [".txt", ".md"]:
        return extract_text_from_text_file(file_path)
    else:
        print(f"Skipping unsupported file format: {file_path.name}")
        return ""

def run_ingestion(force_recreate: bool = True):
    """Scan raw directory, chunk documents, generate embeddings, and upsert to Qdrant."""
    print("Starting document ingestion pipeline...")
    
    raw_dir = Path(config.RAW_DATA_DIR)
    processed_dir = Path(config.PROCESSED_DATA_DIR)
    
    # Ensure directories exist
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Scan files
    files = [f for f in raw_dir.iterdir() if f.is_file()]
    if not files:
        print(f"No files found in {raw_dir}. Please add some PDF, TXT, or MD files.")
        return
        
    all_chunks = []
    
    for file_path in files:
        print(f"Processing: {file_path.name}")
        text = load_document(file_path)
        if not text.strip():
            print(f"No text extracted from {file_path.name}")
            continue
            
        chunks = create_chunks(
            text=text, 
            source_name=file_path.name, 
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )
        all_chunks.extend(chunks)
        print(f"Generated {len(chunks)} chunks from {file_path.name}")
        
    if not all_chunks:
        print("No chunks generated. Ingestion aborted.")
        return
        
    print(f"Total chunks generated: {len(all_chunks)}")
    
    # Save chunks locally
    chunks_path = processed_dir / "chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    print(f"Saved chunks to {chunks_path}")
    
    # Generate Embeddings in batch
    print("Generating embeddings via FastEmbed...")
    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = get_embeddings(texts)
    print("Embeddings generated successfully.")
    
    # Upsert into Qdrant
    qdrant_store = get_qdrant_store()
    qdrant_store.init_collection(force_recreate=force_recreate)
    qdrant_store.upsert_chunks(all_chunks, embeddings)
    
    print("Ingestion pipeline finished successfully!")

if __name__ == "__main__":
    run_ingestion()
