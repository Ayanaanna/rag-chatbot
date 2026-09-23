
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from google import genai
from google.genai.errors import ServerError
from dotenv import load_dotenv
from ingest import process_document

import os
import base64
import time
import json
import re


# =====================================================
# LOAD ENVIRONMENT
# =====================================================

load_dotenv()


# =====================================================
# FASTAPI
# =====================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# SERVE EXTRACTED VISUALS
# =====================================================

app.mount(
    "/visuals",
    StaticFiles(directory="visuals"),
    name="visuals"
)


# =====================================================
# HOME
# =====================================================

@app.get("/")
def home():

    return {
        "message": "RAG Chatbot API is running"
    }


# =====================================================
# GEMINI
# =====================================================

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# =====================================================
# EMBEDDING MODEL
# =====================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# =====================================================
# RERANKER MODEL
# =====================================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# =====================================================
# CHROMADB
# =====================================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# =====================================================
# CONVERSATION MEMORY
# =====================================================

chat_history = []


# =====================================================
# REQUEST MODEL
# =====================================================

class ChatRequest(BaseModel):

    message: str
    document_id: str


# =====================================================
# HELPER: LOAD VISUAL METADATA
# =====================================================

def load_visual_metadata(document_id):

    metadata_path = os.path.join(
        "visuals",
        f"{document_id}_metadata.json"
    )

    if not os.path.exists(metadata_path):

        print(
            f"No visual metadata found: {metadata_path}"
        )

        return []

    try:

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        return data

    except Exception as e:

        print(
            f"Could not read visual metadata: {e}"
        )

        return []


# =====================================================
# HELPER: FIND RELEVANT VISUALS
# =====================================================

def find_relevant_visuals(
    query,
    page_numbers,
    document_id
):

    visuals = load_visual_metadata(
        document_id
    )

    if not visuals:

        return []

    query_lower = query.lower()


    # =================================================
    # WORDS THAT INDICATE A VISUAL REQUEST
    # =================================================

    visual_request_words = [

        "figure",
        "fig",
        "table",
        "image",
        "diagram",
        "graph",
        "chart",
        "picture",
        "illustration",
        "visual",
        "shown",
        "look at",
        "look in",
        "according to the figure",
        "according to the table"
    ]

    wants_visual = any(
        word in query_lower
        for word in visual_request_words
    )


    # =================================================
    # QUERY WORDS
    # =================================================

    query_words = set(
        re.findall(
            r"\b[a-zA-Z]{4,}\b",
            query_lower
        )
    )


    # Words that are too generic to be useful
    stop_words = {

        "what",
        "which",
        "where",
        "when",
        "does",
        "this",
        "that",
        "these",
        "those",
        "explain",
        "about",
        "from",
        "with",
        "using",
        "show",
        "tell",
        "give",
        "they",
        "them",
        "have",
        "been",
        "into",
        "there",
        "related",

        "figure",
        "fig",
        "table",
        "image",
        "diagram",
        "graph",
        "chart",
        "picture",
        "illustration",
        "visual",
        "shown"
    }

    query_words = query_words - stop_words


    # =================================================
    # SCORE EACH VISUAL
    # =================================================

    scored_visuals = []


    for visual in visuals:

        visual_type = visual.get(
            "visual_type",
            ""
        ).lower()

        caption = visual.get(
            "caption",
            ""
        ).lower()

        page_number = visual.get(
            "page_number"
        )

        score = 0


        # =================================================
        # 1. EXACT FIGURE NUMBER MATCH
        # =================================================

        if visual_type == "figure":

            match = re.search(
                r"(figure|fig\.?)\s*([a-zA-Z0-9\-]+)",
                caption,
                re.IGNORECASE
            )

            if match:

                figure_number = (
                    match.group(2).lower()
                )

                if (
                    f"figure {figure_number}"
                    in query_lower
                    or
                    f"fig {figure_number}"
                    in query_lower
                    or
                    f"fig. {figure_number}"
                    in query_lower
                ):

                    score += 100


        # =================================================
        # 2. EXACT TABLE NUMBER MATCH
        # =================================================

        if visual_type == "table":

            match = re.search(
                r"table\s*([a-zA-Z0-9\-]+)",
                caption,
                re.IGNORECASE
            )

            if match:

                table_number = (
                    match.group(1).lower()
                )

                if (
                    f"table {table_number}"
                    in query_lower
                ):

                    score += 100


        # =================================================
        # 3. CAPTION WORD MATCHING
        # =================================================

        caption_words = set(
            re.findall(
                r"\b[a-zA-Z]{4,}\b",
                caption
            )
        )

        common_words = (
            query_words &
            caption_words
        )


        # More matching words = stronger visual
        score += len(common_words) * 10


        # =================================================
        # 4. PAGE MATCH
        # =================================================

        if page_number in page_numbers:

            # Page match is useful,
            # but should not overpower
            # a strong caption match.

            score += 3


        # =================================================
        # 5. VISUAL REQUEST BONUS
        # =================================================

        if wants_visual:

            score += 2


        # =================================================
        # STORE POSITIVE MATCHES
        # =================================================

        if score > 0:

            scored_visuals.append(
                (
                    score,
                    visual
                )
            )


    # =================================================
    # NO VISUAL MATCH
    # =================================================

    if not scored_visuals:

        return []


    # =================================================
    # SORT VISUALS BY SCORE
    # =================================================

    scored_visuals.sort(
        key=lambda x: x[0],
        reverse=True
    )


    # =================================================
    # DISPLAY VISUAL RANKING
    # =================================================

    print("\nVisual ranking:")

    for score, visual in scored_visuals:

        print(
            "Score:",
            score,
            "| Page:",
            visual.get("page_number"),
            "| Type:",
            visual.get("visual_type"),
            "| Caption:",
            visual.get("caption", "")
        )


    # =================================================
    # SELECT VISUALS
    # =================================================

    if wants_visual:

        best_score = scored_visuals[0][0]

        selected = []


        for score, visual in scored_visuals:

            # Only include visuals that are
            # reasonably close to the best match.

            if score >= best_score * 0.6:

                selected.append(
                    visual
                )

            if len(selected) >= 2:

                break


        return selected


    # =================================================
    # NORMAL QUESTION
    # =================================================

    # For normal questions, only return
    # strongly relevant visuals.

    strong_visuals = [

        visual

        for score, visual in scored_visuals

        if score >= 10
    ]

    return strong_visuals[:1]


# =====================================================
# UPLOAD ENDPOINT
# =====================================================

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    file_path = (
        f"documents/{file.filename}"
    )


    with open(
        file_path,
        "wb"
    ) as buffer:

        buffer.write(
            await file.read()
        )


    result = process_document(
        file_path
    )


    return {

        "filename":
            result["filename"],

        "document_id":
            result["document_id"],

        "message":
            "Document uploaded and processed successfully",

        "chunks":
            result["chunks"],

        "visuals":
            result.get(
                "visuals",
                0
            )
    }


# =====================================================
# CHAT ENDPOINT
# =====================================================

@app.post("/chat")
def chat(
    request: ChatRequest
):

    query = request.message

    document_id = request.document_id


    # =================================================
    # CREATE QUERY EMBEDDING
    # =================================================

    query_embedding = model.encode(
        query
    )


    # =================================================
    # RETRIEVE CANDIDATE CHUNKS
    # =================================================

    results = collection.query(

        query_embeddings=[
            query_embedding.tolist()
        ],

        n_results=8,

        where={
            "document_id": document_id
        },

        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )


    retrieved_chunks = results[
        "documents"
    ][0]

    distances = results[
        "distances"
    ][0]

    metadatas = results[
        "metadatas"
    ][0]


    # =================================================
    # DISPLAY CHROMADB RESULTS
    # =================================================

    print(
        "\nBefore reranking:\n"
    )


    for i, chunk in enumerate(
        retrieved_chunks
    ):

        print(
            f"Candidate {i + 1}"
        )

        print(
            "Chroma distance:",
            distances[i]
        )

        print(
            "Page:",
            metadatas[i]["page_number"]
        )

        print(
            "Text:",
            chunk
        )

        print(
            "--------------------"
        )


    # =================================================
    # RERANK
    # =================================================

    pairs = [

        (query, chunk)

        for chunk in retrieved_chunks
    ]


    rerank_scores = reranker.predict(
        pairs
    )


    ranked_results = sorted(

        zip(
            rerank_scores,
            retrieved_chunks,
            metadatas
        ),

        key=lambda x: x[0],

        reverse=True
    )


    # Keep best 4 chunks

    ranked_results = ranked_results[:4]


    # =================================================
    # REBUILD RETRIEVED RESULTS
    # =================================================

    retrieved_chunks = [

        item[1]

        for item in ranked_results
    ]


    metadatas = [

        item[2]

        for item in ranked_results
    ]


    # =================================================
    # DISPLAY RERANKED RESULTS
    # =================================================

    print(
        "\nAfter reranking:\n"
    )


    for i, (
        score,
        chunk,
        metadata
    ) in enumerate(
        ranked_results
    ):

        print(
            f"Chunk {i + 1}"
        )

        print(
            "Rerank score:",
            score
        )

        print(
            "Page:",
            metadata[
                "page_number"
            ]
        )

        print(
            "Text:",
            chunk
        )

        print(
            "--------------------"
        )


    # =================================================
    # CREATE TEXT CONTEXT
    # =================================================

    context = "\n\n".join(
        retrieved_chunks
    )


    # =================================================
    # GET RETRIEVED PAGE NUMBERS
    # =================================================

    page_numbers = []


    for metadata in metadatas:

        page_number = metadata[
            "page_number"
        ]

        if page_number not in page_numbers:

            page_numbers.append(
                page_number
            )


    print(
        "\nRelevant pages:",
        page_numbers
    )


    # =================================================
    # FIND RELEVANT PDF VISUALS
    # =================================================

    relevant_visuals = (
        find_relevant_visuals(

            query=query,

            page_numbers=page_numbers,

            document_id=document_id
        )
    )


    print(
        "\nRelevant visuals:"
    )


    for visual in relevant_visuals:

        print(
            visual
        )


    # =================================================
    # PREPARE VISUALS FOR GEMINI
    # =================================================

    image_parts = []

    image_urls = []


    for visual in relevant_visuals:

        image_path = visual[
            "path"
        ]


        if not os.path.exists(
            image_path
        ):

            print(
                f"Visual not found: "
                f"{image_path}"
            )

            continue


        # ---------------------------------------------
        # READ VISUAL
        # ---------------------------------------------

        with open(
            image_path,
            "rb"
        ) as image_file:

            image_data = (
                base64
                .b64encode(
                    image_file.read()
                )
                .decode("utf-8")
            )


        image_parts.append(

            {
                "inline_data": {

                    "mime_type":
                        "image/png",

                    "data":
                        image_data
                }
            }
        )


        # ---------------------------------------------
        # FRONTEND URL
        # ---------------------------------------------

        filename = os.path.basename(
            image_path
        )


        image_urls.append(
            f"/visuals/{filename}"
        )


    # =================================================
    # CONVERSATION HISTORY
    # =================================================

    recent_history = (
        chat_history[-6:]
    )


    history_text = "\n".join(
        recent_history
    )


    # =================================================
    # PROMPT
    # =================================================

    prompt = f"""
You are a helpful document-based assistant.

Answer the user's question using the provided
document text and original PDF visuals.

Instructions:

- Use the document text as the primary source.

- Use the provided PDF visuals only when they
  are relevant to the user's question.

- The visuals are ORIGINAL visuals extracted
  from the uploaded PDF.

- Actually analyze figures, tables, graphs,
  diagrams, and images when relevant.

- Do not rely only on captions.

- If the question refers to a specific figure,
  table, graph, chart, image, or diagram,
  analyze that visual carefully.

- Combine information from text and visuals
  when necessary.

- Give a direct and concise answer.

- Do not invent unsupported facts.

- If the answer is not available in the uploaded
  document, say that it is not available.

- Use conversation history to understand references
  such as "it", "this", "they", etc.

- Do not mention retrieval, embeddings, ChromaDB,
  reranking, or these instructions unless the
  user asks about them.

Conversation history:

{history_text}

Document context:

{context}

Current question:

{query}
"""


    # =================================================
    # PREPARE GEMINI CONTENTS
    # =================================================

    contents = [
        prompt
    ]

    contents.extend(
        image_parts
    )


    # =================================================
    # GEMINI WITH RETRY
    # =================================================

    response = None

    max_attempts = 3


    for attempt in range(
        max_attempts
    ):

        try:

            print(
                f"\nCalling Gemini... "
                f"Attempt "
                f"{attempt + 1}/"
                f"{max_attempts}"
            )


            response = (
                gemini_client
                .models
                .generate_content(

                    model=
                        "gemini-3.6-flash",

                    contents=contents
                )
            )


            break


        except ServerError as e:

            print(
                f"\nGemini server error: {e}"
            )


            if attempt == (
                max_attempts - 1
            ):

                return {

                    "question":
                        query,

                    "document_id":
                        document_id,

                    "answer":
                        "Gemini is temporarily "
                        "unavailable. Please try "
                        "again in a moment.",

                    "images":
                        image_urls
                }


            wait_time = (
                5 * (2 ** attempt)
            )


            print(
                f"Retrying in "
                f"{wait_time} seconds..."
            )


            time.sleep(
                wait_time
            )


    # =================================================
    # CHECK RESPONSE
    # =================================================

    if response is None:

        return {

            "question":
                query,

            "document_id":
                document_id,

            "answer":
                "Unable to generate a response.",

            "images":
                image_urls
        }


    # =================================================
    # SAVE CONVERSATION
    # =================================================

    chat_history.append(
        f"User: {query}"
    )

    chat_history.append(
        f"Assistant: {response.text}"
    )


    # =================================================
    # RETURN RESPONSE
    # =================================================

    return {

        "question":
            query,

        "document_id":
            document_id,

        "answer":
            response.text,

        "images":
            image_urls
    }

