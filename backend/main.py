from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .src.rag_chain_06 import ask_question

app = FastAPI(
    title="RAG Teaching Assistant API",
    description="API for querying course content using RAG",
    version="1.0.0",
)


# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request Schema
class QuestionRequest(BaseModel):
    question: str


# Root Route
@app.get("/")
def home():
    return {"message": "RAG Teaching Assistant API is running"}


# Question API
@app.post("/ask")
def ask(request: QuestionRequest):

    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        result = ask_question(question)

        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
