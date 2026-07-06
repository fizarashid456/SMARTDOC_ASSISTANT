"""
SmartDoc Assistant — RAG-powered Document Q&A System
Author: Fiza Rashid | github.com/fizarashid456
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from rag_pipeline import RAGPipeline
import uvicorn
import os

app = FastAPI(
    title="SmartDoc Assistant API",
    description="AI-powered document Q&A using RAG (Retrieval-Augmented Generation)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4

class QuestionResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: float

@app.get("/")
def root():
    return {"message": "SmartDoc Assistant is running!", "status": "healthy"}

@app.post("/upload", summary="Upload a PDF document")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF and ingest it into the vector store."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    content = await file.read()
    result = rag.ingest_pdf(content, filename=file.filename)
    return {
        "message": f"Document '{file.filename}' ingested successfully.",
        "chunks_created": result["chunks"],
        "filename": file.filename
    }

@app.post("/ask", response_model=QuestionResponse, summary="Ask a question")
def ask_question(request: QuestionRequest):
    """Ask a question about uploaded documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    result = rag.query(request.question, top_k=request.top_k)
    return QuestionResponse(
        answer=result["answer"],
        sources=result["sources"],
        confidence=result["confidence"]
    )

@app.get("/documents", summary="List all ingested documents")
def list_documents():
    """Get list of all documents in the vector store."""
    return {"documents": rag.list_documents()}

@app.delete("/documents/{filename}", summary="Remove a document")
def delete_document(filename: str):
    """Remove a document from the vector store."""
    rag.delete_document(filename)
    return {"message": f"Document '{filename}' removed."}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
