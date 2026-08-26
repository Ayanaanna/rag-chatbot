from fastapi import FastAPI, UploadFile, File
from ingest import process_document
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv
import os


# -------------------------
# Load environment
# -------------------------

load_dotenv()


# -------------------------
# FastAPI
# -------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "RAG Chatbot API is running"
    }


# -------------------------
# Gemini
# -------------------------

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# -------------------------
# Embedding model
# -------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# -------------------------
# ChromaDB
# -------------------------

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_collection(
    name="documents"
)


# -------------------------
# Conversation memory
# -------------------------

chat_history = []


# -------------------------
# Request model
# -------------------------

class ChatRequest(BaseModel):
    message: str




@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    file_path = f"documents/{file.filename}"

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    chunks = process_document(file_path)

    return {
        "filename": file.filename,
        "message": "Document uploaded and processed successfully",
        "chunks": chunks
    }

# -------------------------
# Chat endpoint
# -------------------------




@app.post("/chat")
def chat(request: ChatRequest):

    query = request.message


    # -------------------------
    # Create query embedding
    # -------------------------

    query_embedding = model.encode(query)


    # -------------------------
    # Retrieve relevant chunks
    # -------------------------

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=2
    )

    retrieved_chunks = results["documents"][0]


    # -------------------------
    # Create context
    # -------------------------

    context = "\n\n".join(retrieved_chunks)


    # -------------------------
    # Create conversation history
    # -------------------------

    history_text = "\n".join(chat_history)


    # -------------------------
    # Create prompt
    # -------------------------

    prompt = f"""
You are a helpful assistant answering questions
using the provided document context.

Use the document context to answer the question.

Use the conversation history to understand
references such as "it", "this", "they", etc.

If the answer is not present in the document context,
say that you don't know based on the provided documents.

Conversation history:
{history_text}

Document context:
{context}

Current question:
{query}
"""


    # -------------------------
    # Gemini
    # -------------------------

    response = gemini_client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )


    # -------------------------
    # Save conversation
    # -------------------------

    chat_history.append(
        f"User: {query}"
    )

    chat_history.append(
        f"Assistant: {response.text}"
    )


    # -------------------------
    # Return response
    # -------------------------

    return {
        "question": query,
        "answer": response.text
    }