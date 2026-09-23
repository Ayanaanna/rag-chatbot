from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import re
import os
import uuid
import json

# Import the visual extractor
from pdf_images import process_pdf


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

    # Get uploaded filename
    filename = os.path.basename(pdf_path)

    # Unique document ID
    document_id = str(uuid.uuid4())

    print("\n===================================")
    print("Processing PDF:", filename)
    print("Document ID:", document_id)
    print("===================================")


    # =====================================================
    # EXTRACT VISUALS
    # =====================================================

    print("\n===================================")
    print("Extracting PDF visuals...")
    print("===================================")

    visuals = process_pdf(pdf_path)

    print(
        f"\nTotal visuals extracted: {len(visuals)}"
    )


    # =====================================================
    # CREATE VISUAL METADATA
    # =====================================================

    visual_metadata = []

    for visual in visuals:

        metadata = {
            "document_id": document_id,
            "filename": filename,
            "page_number": visual["page"],
            "visual_type": visual["type"],
            "path": visual["path"]
        }

        # Caption exists for figures
        if "caption" in visual:
            metadata["caption"] = visual["caption"]

        visual_metadata.append(metadata)


    # =====================================================
    # SAVE VISUAL METADATA
    # =====================================================

    metadata_folder = "visuals"

    os.makedirs(
        metadata_folder,
        exist_ok=True
    )

    metadata_file = os.path.join(
        metadata_folder,
        f"{document_id}_metadata.json"
    )

    with open(
        metadata_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            visual_metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nVisual metadata saved: "
        f"{metadata_file}"
    )


    # =====================================================
    # READ PDF TEXT
    # =====================================================

    reader = PdfReader(pdf_path)


    # -------------------------
    # Chunking configuration
    # -------------------------

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=500,

        chunk_overlap=100,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )


    # =====================================================
    # CREATE CHUNKS WITH PAGE NUMBERS
    # =====================================================

    all_chunks = []

    for page_number, page in enumerate(
        reader.pages
    ):

        page_text = page.extract_text()

        if not page_text:
            continue


        # Normalize whitespace
        page_text = re.sub(
            r"\s+",
            " ",
            page_text
        ).strip()


        print(
            f"\nExtracted text from page "
            f"{page_number + 1}:"
        )

        print(page_text)


        # -------------------------
        # Split page text
        # -------------------------

        page_chunks = splitter.split_text(
            page_text
        )


        # -------------------------
        # Store chunks
        # -------------------------

        for chunk in page_chunks:

            all_chunks.append(
                {
                    "text": chunk,
                    "page_number": page_number + 1
                }
            )


    # =====================================================
    # CHECK CHUNKS
    # =====================================================

    print(
        "\nTotal chunks:",
        len(all_chunks)
    )


    for i, item in enumerate(all_chunks):

        print(
            f"\n--- Chunk {i + 1} ---"
        )

        print(
            "Page:",
            item["page_number"]
        )

        print(
            "Text:",
            item["text"]
        )


    # -------------------------
    # Check if text exists
    # -------------------------

    if not all_chunks:

        raise ValueError(
            "No text could be extracted from this PDF."
        )


    # =====================================================
    # PREPARE CHUNK TEXTS
    # =====================================================

    chunks = [
        item["text"]
        for item in all_chunks
    ]


    # =====================================================
    # CREATE EMBEDDINGS
    # =====================================================

    embeddings = model.encode(
        chunks
    )


    print(
        "\nNumber of embeddings:",
        len(embeddings)
    )

    print(
        "Embedding dimensions:",
        len(embeddings[0])
    )


    # =====================================================
    # STORE IN CHROMADB
    # =====================================================

    collection.add(

        documents=chunks,

        embeddings=embeddings.tolist(),

        ids=[
            f"{document_id}_{i}"
            for i in range(len(chunks))
        ],

        metadatas=[

            {
                "source": filename,
                "document_id": document_id,
                "chunk_index": i,
                "page_number": item["page_number"]
            }

            for i, item in enumerate(all_chunks)
        ]
    )


    print(
        "\nData successfully stored in ChromaDB!"
    )


    # =====================================================
    # RETURN RESULT
    # =====================================================

    return {

        "document_id": document_id,

        "filename": filename,

        "chunks": len(chunks),

        "visuals": len(visuals)
    }


# -------------------------
# Run directly
# -------------------------

if __name__ == "__main__":

    pdf_path = "documents/sample.pdf"

    process_document(pdf_path)