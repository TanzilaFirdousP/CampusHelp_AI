
import os
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import InferenceClient

from retriever import CampusRetriever


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

# Hugging Face model configuration
MODEL_NAME = "openai/gpt-oss-20b"

client = InferenceClient(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY
)

# Initialize FastAPI
app = FastAPI(
    title="CampusHelp AI",
    telemetry={"logs": False}
)

# Initialize retriever once when the backend starts
retriever = CampusRetriever("data/campus_handbook.pdf")


# Request structure
class AskRequest(BaseModel):
    query: str
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"


@app.get("/")
def home():
    return {"message": "CampusHelp AI backend is running!"}


@app.post("/ask")
def ask_question(request: AskRequest):

    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Retrieve relevant chunks based on selected mode
    sources = []

    if request.search_mode == "keyword":
        sources = retriever.keyword_search(query, k=3)

    elif request.search_mode == "semantic":
        sources = retriever.semantic_search(query, k=3)

    elif request.search_mode == "hybrid":
        sources = retriever.hybrid_search(query, k=3)

    # Build context from retrieved chunks
    context = ""

    if sources:
        context = "\n\n".join(
            f"[{source['id']}]\n{source['text']}"
            for source in sources
        )

    # System instructions for the LLM
    if request.search_mode == "none":
        system_prompt = (
            "You are a helpful assistant. Answer the user's question "
            "using your general knowledge. Do not claim that your answer "
            "comes from the campus handbook."
        )
    else:
        system_prompt = (
            "You are CampusHelp AI, a campus handbook assistant. "
            "Answer the user's question ONLY using the provided context. "
            "Do not use outside knowledge or invent information. "
            "Cite the relevant chunk IDs in your answer using square brackets. "
            "If the answer cannot be found in the context, reply exactly: "
            "'I could not find this information in the campus handbook.'"
        )

    user_prompt = f"""
Context:
{context if context else "No handbook context provided."}

Question:
{query}
"""

    # Generate the answer using Hugging Face
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=500,
            temperature=0.2
        )

        answer = response.choices[0].message.content

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM inference failed: {str(e)}"
        )

    return {
        "answer": answer,
        "search_mode": request.search_mode,
        "sources": [
            {
                "id": source["id"],
                "text": source["text"]
            }
            for source in sources
        ]
    }
