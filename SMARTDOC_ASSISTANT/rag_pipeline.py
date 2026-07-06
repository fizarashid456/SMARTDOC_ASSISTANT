"""
RAG Pipeline — Core logic for SmartDoc Assistant
Author: Fiza Rashid
"""

import os
import io
import hashlib
from typing import Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate
import pypdf

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")

PROMPT_TEMPLATE = """
You are a helpful AI assistant that answers questions based ONLY on the provided document context.
Always cite the source document in your answer.
If the answer is not found in the context, say "I couldn't find relevant information in the uploaded documents."

Context:
{summaries}

Question: {question}

Answer (with source citation):
"""

class RAGPipeline:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        self.llm = ChatOpenAI(
            model_name="gpt-4",
            temperature=0.2,
            openai_api_key=OPENAI_API_KEY
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
        )
        self.vectorstore = None
        self.document_registry = {}  # filename -> chunk count

    def _extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes."""
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    def ingest_pdf(self, pdf_bytes: bytes, filename: str) -> dict:
        """Ingest a PDF into the FAISS vector store."""
        text = self._extract_text_from_pdf(pdf_bytes)
        chunks = self.splitter.create_documents(
            [text],
            metadatas=[{"source": filename}] * len(self.splitter.split_text(text))
        )
        chunks = self.splitter.create_documents([text])
        for chunk in chunks:
            chunk.metadata["source"] = filename

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        self.document_registry[filename] = len(chunks)
        self.vectorstore.save_local("data/faiss_index")

        return {"chunks": len(chunks), "filename": filename}

    def query(self, question: str, top_k: int = 4) -> dict:
        """Retrieve relevant chunks and generate an answer."""
        if self.vectorstore is None:
            return {
                "answer": "No documents uploaded yet. Please upload a PDF first.",
                "sources": [],
                "confidence": 0.0
            }

        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["summaries", "question"]
        )

        chain = RetrievalQAWithSourcesChain.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": top_k}),
            chain_type_kwargs={"prompt": prompt}
        )

        result = chain({"question": question})
        docs = self.vectorstore.similarity_search_with_score(question, k=top_k)

        sources = [
            {"filename": doc.metadata.get("source", "unknown"),
             "excerpt": doc.page_content[:200] + "...",
             "score": float(score)}
            for doc, score in docs
        ]

        avg_score = sum(s["score"] for s in sources) / len(sources) if sources else 0
        confidence = max(0.0, min(1.0, 1.0 - avg_score / 2))

        return {
            "answer": result.get("answer", "No answer generated."),
            "sources": sources,
            "confidence": round(confidence, 3)
        }

    def list_documents(self) -> list:
        return [
            {"filename": name, "chunks": count}
            for name, count in self.document_registry.items()
        ]

    def delete_document(self, filename: str):
        if filename in self.document_registry:
            del self.document_registry[filename]
