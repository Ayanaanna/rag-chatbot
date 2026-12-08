# RAG Chatbot – AI-Powered Document Question Answering

A full-stack Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions based on their content. The application retrieves relevant document chunks using semantic search, reranks them based on relevance, and uses Google Gemini to generate context-aware answers.

## Features

- **Document Upload:** Upload documents through an interactive React interface.
- **Document Processing:** Extract text and split documents into smaller overlapping chunks.
- **Semantic Search:** Generate vector embeddings using Sentence Transformers (MiniLM).
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Relevant Context Retrieval:** Retrieve the top 8 relevant document chunks for each query.
- **CrossEncoder Reranking:** Rerank retrieved chunks using a CrossEncoder model and select the top 4 most relevant chunks.
- **AI-Powered Responses:** Use Google Gemini API to generate answers based on the retrieved document context.
- **Interactive Chat Interface:** Ask questions and receive responses through a React frontend.
- **Docker Support:** Containerize and run the application using Docker Compose.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React.js |
| Backend | Python, FastAPI |
| Embedding Model | Sentence Transformers – MiniLM |
| Reranking Model | CrossEncoder – MS MARCO |
| Vector Database | ChromaDB |
| LLM | Google Gemini API |
| Containerization | Docker, Docker Compose |

## RAG Architecture

The application follows a Retrieval-Augmented Generation pipeline to provide answers grounded in uploaded documents.

### Document Ingestion Pipeline

1. **Document Upload:** Users upload documents through the frontend.
2. **Text Extraction:** Extract textual content from the uploaded documents.
3. **Text Chunking:** Split extracted text into chunks of 500 characters with an overlap of 100 characters.
4. **Embedding Generation:** Convert each chunk into a 384-dimensional vector using the MiniLM embedding model.
5. **Vector Storage:** Store the generated embeddings and associated document chunks in ChromaDB.

### Query Processing Pipeline

1. **User Query:** The user enters a question through the chat interface.
2. **Query Embedding:** Convert the question into a vector using the embedding model.
3. **Semantic Retrieval:** Retrieve the top 8 relevant chunks from ChromaDB based on vector similarity.
4. **Reranking:** Use a CrossEncoder model (MS MARCO) to evaluate query-document relevance and rerank the retrieved chunks.
5. **Context Selection:** Select the top 4 most relevant chunks.
6. **Response Generation:** Pass the question and retrieved context to Google Gemini API.
7. **Answer:** Return the generated response to the React frontend.

## Architecture Diagram

```text
             DOCUMENT INGESTION

        User uploads a document
                  |
                  v
            FastAPI Backend
                  |
                  v
             Text Extraction
                  |
                  v
             Text Chunking
          (500 chars, overlap 100)
                  |
                  v
          MiniLM Embeddings
          (384 dimensions)
                  |
                  v
              ChromaDB
                  |
                  v
             Stored Vectors


              QUERY PROCESSING

             User Question
                  |
                  v
          FastAPI /chat API
                  |
                  v
          Generate Query Vector
                  |
                  v
          ChromaDB Retrieval
             (Top 8 chunks)
                  |
                  v
           CrossEncoder Reranking
                  |
                  v
             Select Top 4
                  |
                  v
          Retrieved Context
                  |
                  v
             Gemini API
                  |
                  v
           Generated Answer
                  |
                  v
            React Frontend
```

## Project Structure

```text
rag-chatbot/
│
├── frontend/              # React frontend
│
├── rag-project/           # FastAPI backend and RAG implementation
│
├── docker-compose.yml     # Docker service configuration
│
├── .gitignore
│
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/upload` | Upload and process documents |
| POST | `/chat` | Ask questions and receive AI-generated answers |

## Installation and Setup

### Prerequisites

- Python 3.10+
- Node.js and npm
- Docker Desktop
- Google Gemini API key

### 1. Clone the repository

```bash
git clone https://github.com/Ayanaanna/rag-chatbot.git

cd rag-chatbot
```

### 2. Configure environment variables

Create the backend `.env` file in the location expected by the Docker Compose configuration.

Add the required configuration values, including your Google Gemini API key.

**Important:** Refer to the backend configuration for the exact environment variable names.

### 3. Run using Docker Compose

```bash
docker compose up --build
```

This builds and starts the frontend and backend services based on the Docker Compose configuration.

### 4. Access the application

- Frontend: http://localhost
- Backend API: http://localhost:8000
- API Documentation: http://localhost:8000/docs

Check the Docker Compose configuration if you change the default ports.

## Key Concepts Implemented

- **Retrieval-Augmented Generation (RAG):** Combines information retrieval with LLM-based response generation.
- **Vector Embeddings:** Represents text as numerical vectors to enable semantic similarity search.
- **Semantic Search:** Retrieves relevant content based on meaning rather than exact keyword matching.
- **CrossEncoder Reranking:** Improves retrieval relevance by scoring query and document pairs together.
- **Vector Database:** Uses ChromaDB to store and search document embeddings.
- **Context-Aware Generation:** Provides retrieved document context to Gemini to generate relevant answers.

## Future Improvements

- Support for multiple document formats.
- Conversation history and memory.
- Source citations for generated answers.
- Streaming responses.
- RAG evaluation using retrieval and generation metrics.
- Improved document management.

## Author

**Ayana Soman**

- GitHub: [Ayanaanna](https://github.com/Ayanaanna)
- LinkedIn: [Ayana Soman](https://www.linkedin.com/in/ayanasoman/)

---

*Developed as an AI-powered document question-answering application using Retrieval-Augmented Generation.*
