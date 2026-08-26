from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv
import os


# -------------------------
# Load environment
# -------------------------

load_dotenv()

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# -------------------------
# Embedding model
# -------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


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
# Chat loop
# -------------------------

while True:

    query = input("\nYou: ")

    # Exit chatbot
    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break


    # -------------------------
    # Convert question to embedding
    # -------------------------

    query_embedding = model.encode(query)


    # -------------------------
    # Retrieve relevant chunks
    # -------------------------

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=2,
        include=["documents", "distances", "metadatas"]
    )

    retrieved_chunks = results["documents"][0]
    distances = results["distances"][0]


    # -------------------------
    # Display retrieved chunks
    # -------------------------

    print("\nRetrieved chunks:\n")

    for i, chunk in enumerate(retrieved_chunks):

        print(f"Chunk {i + 1}")
        print("Distance:", distances[i])
        print("Text:", chunk)
        print("--------------------")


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
references such as "it", "they", "this", etc.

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
    # Display answer
    # -------------------------

    print("\nBot:", response.text)


    # -------------------------
    # Save conversation
    # -------------------------

    chat_history.append(f"User: {query}")
    chat_history.append(f"Assistant: {response.text}")