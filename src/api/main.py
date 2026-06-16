from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import shutil
from pathlib import Path

import src.config as config
from src.retrieval.retriever import retrieve
from src.llm.gemini import generate_answer
from src.ingestion.loader import run_ingestion

app = FastAPI(
    title="Custom RAG Pipeline API",
    description="An end-to-end RAG system using FastEmbed, Qdrant, and Gemini",
    version="1.0.0"
)

# Enable CORS for frontend/Web UI integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str
    limit: Optional[int] = None
    threshold: Optional[float] = None

class SourceInfo(BaseModel):
    score: float
    source: str
    chunk_index: int
    text: str

class AskResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]

@app.get("/", response_class=HTMLResponse)
def read_root():
    static_file = Path(__file__).resolve().parent / "static" / "index.html"
    if not static_file.exists():
        raise HTTPException(status_code=404, detail="Web UI template not found.")
    return FileResponse(static_file)

@app.get("/ui", response_class=HTMLResponse)
def read_ui():
    return read_root()

@app.get("/health")
def read_health():
    return {
        "status": "online",
        "message": "Custom RAG Pipeline API is running.",
        "config": {
            "collection_name": config.COLLECTION_NAME,
            "qdrant_host": config.QDRANT_HOST,
            "qdrant_port": config.QDRANT_PORT,
            "top_k": config.TOP_K,
            "similarity_threshold": config.SIMILARITY_THRESHOLD
        }
    }

@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    try:
        limit = request.limit if request.limit is not None else config.TOP_K
        threshold = request.threshold if request.threshold is not None else config.SIMILARITY_THRESHOLD
        
        chunks = retrieve(request.question, limit=limit, threshold=threshold)
        answer = generate_answer(request.question, chunks)
        
        sources = []
        for chunk in chunks:
            sources.append(SourceInfo(
                score=chunk.get("score", 0.0),
                source=chunk.get("source", "unknown"),
                chunk_index=chunk.get("chunk_index", 0),
                text=chunk.get("text", "")
            ))
            
        return AskResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.post("/ingest")
def trigger_ingestion(background_tasks: BackgroundTasks, force_recreate: bool = True):
    """Trigger the document ingestion pipeline asynchronously."""
    try:
        background_tasks.add_task(run_ingestion, force_recreate=force_recreate)
        return {"status": "success", "message": "Ingestion pipeline triggered in the background."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to trigger ingestion: {str(e)}")

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a raw document (PDF, TXT, MD) to raw/ folder."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".txt", ".md"]:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, and MD files are supported.")
        
    raw_dir = Path(config.RAW_DATA_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = raw_dir / file.filename
    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {
            "status": "success", 
            "message": f"File '{file.filename}' uploaded successfully.",
            "path": str(file_path)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {str(e)}")

@app.get("/files")
def list_files():
    """List raw files currently stored in data/raw."""
    raw_dir = Path(config.RAW_DATA_DIR)
    if not raw_dir.exists():
        return {"files": []}
    files = [f.name for f in raw_dir.iterdir() if f.is_file()]
    return {"files": files}
