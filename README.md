# Semantic Search & RAG over PDFs

A project I'm building during my internship at The Hindu. I'm building it in phases to learn how document AI works from scratch:

1. **Semantic Search** (done): upload a PDF, ask a question in plain English, and get back the exact passages that match, with page numbers.
2. **RAG, Retrieval Augmented Generation** (done): a chatbot that answers questions about your PDFs, using the Phase 1 search as its tool.
3. **Knowledge Graphs** (next).

## Tech stack

| Part | What I used | What it does here |
|---|---|---|
| PDF storage | MinIO (Docker) | Stores the original PDF files |
| Queue | RabbitMQ (Docker) | Lets an upload return quickly while the slow processing runs in the background |
| Task status | SQLite (`tasks.db`) | Tracks each PDF's status and which chunks were stored |
| Text extraction | PyMuPDF | Pulls text blocks from each page, with their bounding boxes |
| Chunking | Paragraph (block) based, with overlap | About 100 words per chunk, about 10 words of overlap |
| Embedding model | `all-MiniLM-L6-v2` | Turns text into a 384-number vector. Symmetric retrieval: the same model embeds both the documents and the questions |
| Vector DB | Cloudflare Vectorize (cloud) | Stores the vectors and finds the ones closest to a question |
| API and UI | FastAPI, plus one HTML/JS page | Upload, document list, search and chat in the browser |
| Agent | LangGraph | Runs the chatbot loop and remembers the conversation |
| Tools | MCP (Model Context Protocol) | Offers the search tool to the LLM in a standard way |
| LLMs | Gemini, then Cloudflare Workers AI, then Ollama | If one fails, the next one is tried |

## How it works

### Phase 1: Uploading and indexing a PDF

The backend runs as two separate programs, and you need both running:

- **`main.py`** (FastAPI) handles the upload and answers right away. It saves the PDF to MinIO, adds a row to SQLite with status `UPLOADED`, and puts a message on the `pdf_tasks` RabbitMQ queue. It does not do any chunking or embedding itself.
- **`worker.py`** takes messages from the queue one at a time and runs the slow pipeline in `ingest.py`:
  1. Downloads the PDF from MinIO
  2. **Extracts** the text blocks page by page (`extraction.py`)
  3. **Chunks** the blocks into pieces of about 100 words, carrying about 10 words of overlap into the next chunk. A block longer than 100 words is split by sentences instead (`chunking.py`)
  4. **Embeds** every chunk into a 384-dimensional vector (`embeddings.py`)
  5. **Inserts** the vectors into Vectorize along with metadata: `pdf_id`, filename, page number, chunk index, character offsets, word count and the chunk text (`vectorize_insert.py`)
  6. Records each stored chunk in the `chunks` table in SQLite (`database.py`)

The status goes `UPLOADED` → `PROCESSING` → `INDEXED`. If processing fails, the worker puts the message back on the queue and tries again, up to 3 times. After that the PDF is marked `FAILED` and the message goes to the dead-letter queue `pdf_tasks_dlq`. Because the status lives in SQLite and not in the worker's memory, the worker can crash and carry on with unfinished PDFs when it restarts.

Every vector's ID is built the same way: `{pdf_id}_p{page_number}_c{chunk_index}`. To delete a PDF, `vectorize_delete.py` rebuilds those IDs from the SQLite `chunks` table, so it never has to download or re-chunk the PDF.

### Phase 1: Searching

`GET /search` embeds the question with the same model, asks Vectorize for the closest chunks, and returns their text straight from the vector metadata. Pass a `pdf_id` to search only one PDF.

### Phase 2: The RAG chatbot

`rag.py` builds a small LangGraph agent:

- **The graph:** an `agent` node that calls the LLM, and a `tools` node that runs whatever tool the LLM asked for. They loop until the LLM writes its final answer, with a cap of 4 tool rounds.
- **Tools over MCP:** `mcp_server.py` defines two tools: `search_documents` (the Phase 1 search) and `get_highlighted_chunk` (re-reads the exact text of a passage from the PDF in MinIO). `rag.py` connects to this server inside the same process and gives the tools to the LLM, which decides for itself when to call them.
- **Fallback between 3 LLMs:** `llm_providers.py` sets up Gemini (main), Cloudflare Workers AI (backup) and Ollama (runs locally, last resort). If one fails, the next one is tried and the UI is told about the switch. Set `OLLAMA_ONLY=true` in `.env` to skip straight to Ollama.
- **Memory:** each browser tab sends its own `thread_id`, and LangGraph's `InMemorySaver` keeps that thread's messages, so you can ask follow-up questions. This memory lives in RAM, so it's cleared whenever `main.py` restarts.
- **Streaming:** `/ask/stream` sends the answer to the browser piece by piece using Server-Sent Events (SSE). The events are `token`, `tool_start`, `tool_end`, `provider_switch`, `done` and `error`.

The system prompt tells the LLM to answer only from the passages the search returns, mention the page numbers, and say so if the answer isn't in the documents.

## API endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/upload` | Upload a PDF (form field `file`) |
| GET | `/documents` | List uploaded PDFs and their status |
| DELETE | `/documents/{pdf_id}` | Delete a PDF from Vectorize, MinIO and SQLite |
| GET | `/search?query=...&top_k=3&pdf_id=...` | Semantic search |
| GET | `/ask?question=...&pdf_id=...&thread_id=...` | Ask the chatbot and wait for the full answer (JSON) |
| GET | `/ask/stream?question=...&pdf_id=...&thread_id=...` | Ask the chatbot and stream the answer (SSE) |

`pdf_id` is optional everywhere. Leave it out to search all PDFs.

## Project structure

```
docker-compose.yml       MinIO + RabbitMQ
pyproject.toml           Dependencies (replaces requirements.txt)
.env                     Your keys and settings (never committed)
tasks.db                 SQLite database (created automatically)
src/
  config.py              Reads settings from .env
  main.py                FastAPI app: API endpoints, serves the UI
  worker.py              RabbitMQ consumer: retries, dead-letter queue
  ingest.py              The indexing pipeline for one PDF
  extraction.py          PyMuPDF text blocks
  chunking.py            ~100-word chunks with overlap
  embeddings.py          all-MiniLM-L6-v2
  storage.py             MinIO upload, download, delete
  database.py            SQLite: tasks and chunks tables
  vectorize_setup.py     One-time index setup, plus the shared Cloudflare client
  vectorize_insert.py    Insert vectors (REST API)
  vectorize_query.py     Query vectors (REST API)
  vectorize_delete.py    Delete vectors (Cloudflare SDK)
  retrieval.py           Re-reads a passage's exact text from the PDF in MinIO
  mcp_server.py          MCP tools for the chatbot
  llm_providers.py       Gemini, Cloudflare Workers AI and Ollama clients
  rag.py                 LangGraph agent: fallback, memory, streaming
  static/index.html      The web UI
```

## Running it locally

### What you need first

- Python 3.11 or newer
- Docker Desktop (on Windows it needs WSL2; I used Ubuntu)
- A Cloudflare account, with an API token that has **Vectorize** edit permission and **Workers AI** permission
- A Gemini API key (from Google AI Studio)
- Ollama installed, with a model pulled, for example `ollama pull qwen2.5:3b`

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate
```

Run `deactivate` when you want to leave it.

### 2. Install the dependencies

```powershell
pip install -e .
```

This reads `pyproject.toml`. The `-e` means "editable": changes to the code take effect without reinstalling.

### 3. Create a `.env` file in the project root

These are example values. The MinIO ones match `docker-compose.yml`.

```
# MinIO
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=admin
MINIO_SECRET_KEY=admin123
MINIO_BUCKET_NAME=pdfs

# Cloudflare
CLOUDFLARE_ACCOUNT_ID=your-account-id
CLOUDFLARE_API_TOKEN=your-api-token
VECTORIZE_INDEX_NAME=semantic-search

# LLMs
GEMINI_API_KEY=your-gemini-key
OLLAMA_MODEL=qwen2.5:3b

# Optional (defaults shown)
# GEMINI_MODEL=gemini-3.7-flash
# CLOUDFLARE_WORKERS_AI_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast
# OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_ONLY=false
```

### 4. Start MinIO and RabbitMQ

Open Docker Desktop first, then run:

```powershell
docker compose up -d
```

- MinIO console: http://127.0.0.1:9001 (login `admin` / `admin123`), where you can see every uploaded PDF
- RabbitMQ management: http://127.0.0.1:15672 (login `guest` / `guest`), where you can see the queues

### 5. Create the Vectorize index (first time only)

```powershell
python src/vectorize_setup.py
```

This creates a 384-dimension index that uses cosine similarity, plus metadata indexes on `pdf_id`, `page_number` and `chunk_index` so that searches can filter on them. You can see it in the Cloudflare dashboard under AI → Vectorize.

### 6. Download the embedding model (first time only)

`embeddings.py` switches Hugging Face to offline mode (`HF_HUB_OFFLINE=1`) so the app can start without internet. The catch is that on the very first run, the model isn't downloaded yet. Download it once with:

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

### 7. Run both backend programs, each in its own terminal

```powershell
python src/main.py
```

```powershell
python src/worker.py
```

Then open http://127.0.0.1:8000.

## Testing one stage at a time

Most files in `src/` have their own `if __name__ == "__main__":` block, so you can run a single stage without the whole upload → queue → worker flow:

- `python src/extraction.py` asks for a PDF path and prints the first few blocks
- `python src/chunking.py` prints every chunk with its word count and character range
- `python src/embeddings.py` embeds a PDF's chunks and prints the first few vectors
- `python src/vectorize_query.py` runs a search from the terminal
- `python src/llm_providers.py` checks that each of the 3 LLMs responds
- `python src/mcp_server.py` lists the MCP tools and runs one search through them
- `python src/rag.py` starts a chat in the terminal, with memory across turns

## What I learned along the way

1. Creating the repo on GitHub first, then cloning it and working locally
2. Creating a `.venv` virtual environment, and activating and deactivating it
3. Setting up the project with modularity first: one file per job in `src/`
4. `pyproject.toml` (replaces `requirements.txt`), `.gitignore` (files git should never commit) and `.env` (settings that change per machine, kept out of the code)
5. Running services in Docker, which on Windows needs WSL (Ubuntu)
6. Moving slow work off the web request with a queue, and making the worker safe to crash and retry
7. Embeddings and vector search: one model for documents and questions, cosine similarity, metadata filters
8. Tool calling: letting the LLM decide when to search instead of always searching
9. MCP for offering tools in a standard way, and LangGraph for the agent loop and memory
10. Falling back between LLM providers, and why each SDK's own retries had to be lowered so the fallback happens in seconds, not minutes
11. Streaming answers to the browser with Server-Sent Events
