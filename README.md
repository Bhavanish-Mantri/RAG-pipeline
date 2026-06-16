# AetherRAG - Custom RAG Pipeline

A custom, end-to-end Retrieval-Augmented Generation (RAG) pipeline built using Python, FastAPI, FastEmbed (CPU-optimized embeddings), Qdrant (Vector Database), and Google Gemini 1.5 Flash (for grounded LLM response generation).

It supports uploading PDF, TXT, and MD documents, splitting them into overlapping semantic chunks, indexing them with embeddings, searching for similar context, and answering user queries strictly based on the documents.

---

## 🚀 Key Features

*   **Document Ingestion Pipeline**: Auto-extracts text from uploaded PDF, TXT, and MD files.
*   **Word-Aligned Overlapping Chunker**: Clean text processing using sliding-window chunking.
*   **FastEmbed Vectorization**: Extremely fast CPU-based embedding generation using `BAAI/bge-small-en-v1.5`.
*   **Deterministic Chunk Upserting**: String IDs are converted into deterministic UUIDs to prevent duplicated chunks in Qdrant on re-indexing.
*   **Modern Qdrant Query API**: Uses Qdrant's latest unified `query_points` API for vector searches.
*   **Strict Gemini Answers**: Zero hallucination generator prompt enforcing "I don't know" fallback when context is absent.
*   **Web Dashboard UI**: A premium dark-themed web console with glassmorphism design, real-time settings configuration, upload options, and sources visualizer.
*   **Background Tasks**: Runs document ingestion as a background service so the API remains responsive.

---

## 📂 Project Structure

```text
rag-pipeline/
│
├── data/
│   ├── raw/                 # Put raw documents here (PDF, TXT, MD)
│   │   └── notes.txt        # Sample notes file
│   │
│   └── processed/
│       └── chunks.json      # Raw JSON backup of chunk data
│
├── src/
│   ├── ingestion/
│   │   ├── loader.py        # Extract text from files and coordinate ingestion
│   │   └── chunker.py       # Slide text into word-aligned chunks
│   │
│   ├── embeddings/
│   │   └── embedder.py      # Generate vectors using FastEmbed
│   │
│   ├── vectorstore/
│   │   └── qdrant_client.py # Create collection and query/upsert points
│   │
│   ├── retrieval/
│   │   └── retriever.py     # Search Qdrant using embedded queries
│   │
│   ├── llm/
│   │   └── gemini.py        # Generate grounded responses via Gemini 1.5 Flash
│   │
│   ├── api/
│   │   ├── static/
│   │   │   └── index.html   # Web Dashboard UI console
│   │   └── main.py          # FastAPI application server
│   │
│   └── config.py            # Loads configuration from environment/.env
│
├── tests/
│   ├── test_api.py          # Unit tests for API endpoints
│   └── test_chunker.py      # Unit tests for text splitters
│
├── .env                     # Local environment variables
├── requirements.txt         # Project requirements
└── README.md                # Project documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have the following installed on your machine:
*   Python 3.10+
*   Docker (for Qdrant database)

### 2. Clone and Initialize Project
Navigate to the root directory and create a virtual environment:
```powershell
# Create venv
python -m venv .env

# Install requirements
.venv\Scripts\pip install -r requirements.txt
```

### 3. Start Qdrant Docker Container
Start a local Qdrant instance:
```powershell
docker run -d -p 6333:6333 -p 6334:6334 --name qdrant qdrant/qdrant
```

### 4. Configuration (.env)
Rename or update the `.env` file in the root directory and insert your Google Gemini API Key:
```env
GEMINI_API_KEY=your_real_gemini_api_key
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=college_notes
SIMILARITY_THRESHOLD=0.70
TOP_K=5
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

---

## 💻 Running the Application

### 1. Run Ingestion Pipeline
To index any documents inside `data/raw/` (e.g. the default `notes.txt` provided):
```powershell
.venv\Scripts\python -m src.ingestion.loader
```

### 2. Start FastAPI Server
Start the development server:
```powershell
.venv\Scripts\uvicorn src.api.main:app --reload
```
The API documentation will be available at `http://localhost:8000/docs`.

### 3. Open Web Dashboard UI
Open your browser and navigate to:
```text
http://localhost:8000/ui
```
This is a custom Web Console to:
*   Upload documents (`.pdf`, `.txt`, `.md`).
*   Re-index the database.
*   Configure similarity threshold and top-K parameter values in real-time.
*   Query the RAG pipeline and view generated answers alongside mapped sources and similarity scores.

---

## 📡 API Reference

### Welcome / Status
*   **Endpoint**: `GET /`
*   **Response**: Returns service online status and active RAG parameters.

### Ask Question
*   **Endpoint**: `POST /ask`
*   **Request Body**:
    ```json
    {
      "question": "What is the attendance requirement?",
      "limit": 5,
      "threshold": 0.70
    }
    ```
*   **Response**:
    ```json
    {
      "answer": "Students must maintain 75% attendance in each subject.",
      "sources": [
        {
          "score": 0.8017,
          "source": "notes.txt",
          "chunk_index": 0,
          "text": "Attendance Policy..."
        }
      ]
    }
    ```

### Ingest Documents
*   **Endpoint**: `POST /ingest`
*   **Query Params**: `force_recreate=true` (Recreates collection)
*   **Response**: Triggers collection building in background.

### Upload Document
*   **Endpoint**: `POST /upload`
*   **Form Data**: `file` (Supports PDF, TXT, MD)
*   **Response**: Saves file to raw/ folder.

### List Uploaded Files
*   **Endpoint**: `GET /files`
*   **Response**: Returns list of filenames currently stored in `data/raw`.

---

## 🧪 Running Tests

Run unit tests inside the virtual environment:
```powershell
.venv\Scripts\python -m pytest
```
All tests are implemented using mocks to verify endpoint integration and chunking split functions.
