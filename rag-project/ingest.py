from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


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

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# -------------------------
# Process document
# -------------------------

def process_document(pdf_path):

    # Read PDF
    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"


    # -------------------------
    # Chunking
    # -------------------------

    chunk_size = 500
    overlap = 100

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start = end - overlap


    print("Total characters:", len(text))
    print("Number of chunks:", len(chunks))


    # -------------------------
    # Embeddings
    # -------------------------

    embeddings = model.encode(chunks)


    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))


    # -------------------------
    # Store in ChromaDB
    # -------------------------

    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=[
            f"doc_{i}"
            for i in range(len(chunks))
        ]
    )


    print("Data successfully stored in ChromaDB!")


    return len(chunks)



if __name__ == "__main__":

    process_document(
        "documents/AI_notes.pdf"
    )