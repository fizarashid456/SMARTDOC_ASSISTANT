# SmartDoc Assistant 🤖📄
**AI-powered Document Q&A using RAG (Retrieval-Augmented Generation)**  
Author: **Fiza Rashid** | [github.com/fizarashid456](https://github.com/fizarashid456)

---

## What It Does
Upload any PDF → Ask questions in plain English → Get accurate answers with source citations.

Built with **LangChain + FAISS + OpenAI GPT-4 + FastAPI**.

## Tech Stack
- **LangChain** — RAG pipeline orchestration
- **FAISS** — Vector store for semantic search
- **OpenAI GPT-4** — Answer generation
- **FastAPI** — REST API backend
- **pypdf** — PDF text extraction

## Setup

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# 3. Run the API
python -m app.main
# → API running at http://localhost:8000
# → Docs at http://localhost:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question |
| GET | `/documents` | List uploaded documents |
| DELETE | `/documents/{name}` | Remove a document |

## Example Usage

```python
import requests

# Upload PDF
with open("my_document.pdf", "rb") as f:
    r = requests.post("http://localhost:8000/upload", files={"file": f})

# Ask a question
r = requests.post("http://localhost:8000/ask", json={
    "question": "What is the main conclusion of this document?",
    "top_k": 4
})
print(r.json()["answer"])
print(r.json()["sources"])
```

## How RAG Works
```
PDF Upload → Text Extraction → Chunking (800 chars) → FAISS Embedding
     ↓
User Question → Semantic Search → Top-K Chunks Retrieved
     ↓
GPT-4 generates answer using only retrieved context + cites source
```

---
*Project by Fiza Rashid — fizarashid456@gmail.com*
