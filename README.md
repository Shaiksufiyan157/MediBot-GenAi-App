# 🩺 MedRAG (MediBot) — Agentic Medical RAG Assistant

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Pinecone](https://img.shields.io/badge/Pinecone-Hybrid%20Search-000000?logo=pinecone&logoColor=white)](https://www.pinecone.io/)
[![Cohere](https://img.shields.io/badge/Cohere-Rerank%20v3-39594D)](https://cohere.com/)
[![Groq](https://img.shields.io/badge/Groq-Qwen%203.8%2027B-F55036)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**MedRAG (MediBot)** is an end-to-end, agentic Retrieval-Augmented Generation (RAG) medical assistant that answers clinical questions strictly from verified medical documentation. It combines dense-sparse hybrid search in Pinecone, precision reranking with Cohere v3, and ultra-fast inference via Groq—wrapped in a responsive FastAPI web interface with a side-by-side **Retrieved Sources** panel for full transparency.

🔗 **Live Demo:** [medical-ai-agent-ak95.onrender.com](https://medical-ai-agent-ak95.onrender.com)  
*(Note: Hosted on free-tier infrastructure; the first query may take a few extra seconds to warm up.)*

> [!CAUTION]
> **Medical Disclaimer:** MedRAG / MediBot is an educational and research application, not a substitute for professional medical advice, diagnosis, or treatment. Always verify clinical information with a qualified healthcare professional and primary medical guidelines.

---

## 📊 Performance & Optimization Metrics

To eliminate the latency and cost bottlenecks of an earlier multi-call LLM relevance scorer (4–8 LLM calls/query), the pipeline was consolidated into **Dense-Sparse Hybrid Search + Single-Pass Cohere Rerank + Single-Pass Groq Generation**. All iterations were benchmarked end-to-end using **LangSmith** and **DeepEval**.

| Metric | Optimization Impact | How It Was Achieved |
| :--- | :--- | :--- |
| **DeepEval Contextual Relevancy** | **0.49 → 0.55 (+12.2%)** | Introduced dense-sparse hybrid search in Pinecone with Cohere Rerank (Top-3) |
| **Per-Query Token Consumption** | **-59% to -75% (~70% avg)** | Replaced 4–8 LLM relevance-scoring calls with a single non-LLM Cohere Rerank pass |
| **LLM Inference Cost** | **Up to -73%** | Eliminated redundant LLM scoring calls and narrowed context to Top-3 passages |
| **End-to-End Query Latency** | **-62% to -66%** | Consolidated retrieval/reranking + single high-speed generation pass via Groq |

---

## ✨ Key Features

- **Dense-Sparse Hybrid Retrieval:** Combines semantic vector search with keyword/sparse search in Pinecone to capture both clinical intent and exact medical terminology (e.g., drug names, dosages, contraindications).
- **Precision Reranking:** Uses **Cohere Rerank English v3** to score retrieved chunks and pass only the **Top-3** most relevant passages to the LLM.
- **High-Speed Grounded Generation:** Powered by **Groq (Qwen 3.8 27B)** with strict context-grounding prompts to minimize hallucinations.
- **Conversational Memory & Query Enhancement:** Uses LangGraph conversation history to rewrite and enhance follow-up clinical queries automatically.
- **Transparent Source Verification:** Responsive web UI featuring a **Retrieved Sources** drawer so users can inspect the exact passages, titles, and page numbers behind every response.
- **Observability & Evaluation Ready:** Built-in **LangSmith** trace monitoring for token usage, retrieval latency, and per-query cost benchmarking, paired with **DeepEval** quality scoring.
- **Containerized Deployment:** Ready-to-run **Docker** configuration and FastAPI backend with `/health` and `/chat` endpoints.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Browser UI] -->|POST /chat| B[FastAPI Server - app.py]
    B --> C[LangGraph Medical Agent - backend.py]
    C --> D[Query Enhancement Node<br/>Uses Conversation History]
    D --> E{Hybrid Search - Pinecone}
    E -->|Semantic Meaning| F[Dense Retriever<br/>all-MiniLM-L6-v2]
    E -->|Exact Medical Terms| G[Sparse Retriever<br/>Pinecone Sparse]
    F --> H[Cohere Rerank English v3<br/>Selects Top-3 Passages]
    G --> H
    H --> I[Groq LLM - Qwen 3.8 27B<br/>Strict Context-Grounded Generation]
    I --> J[Answer + Retrieved Source Metadata]
    J --> A
```

### How the RAG Pipeline Works
1. The FastAPI `/chat` route receives the user's clinical query.
2. The query-enhancement node uses recent conversation history to refine follow-up questions.
3. Dense and sparse Pinecone retrievers execute hybrid search in parallel.
4. **Cohere Rerank v3** scores the combined candidates and retains the **Top-3** passages.
5. The reranked passages are assembled into a verified context block.
6. **Groq** generates a grounded response strictly from the supplied context and conversation history.
7. The API returns the synthesized answer alongside the source metadata for the UI drawer.

---

## 🛠️ Technology Stack

| Area | Technology |
| :--- | :--- |
| **Web Framework** | FastAPI, Uvicorn |
| **Agent Orchestration** | LangGraph, LangChain |
| **LLM Inference** | Groq (`Qwen 3.8 27B`) |
| **Reranking** | Cohere Rerank English v3 |
| **Vector Database** | Pinecone (Serverless AWS `us-east-1`) |
| **Dense Embeddings** | FastEmbed / Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Sparse Retrieval** | Pinecone Sparse Embeddings |
| **Observability & Eval** | LangSmith, DeepEval |
| **Document Ingestion** | PyPDF, LangChain Text Splitters |
| **Frontend** | HTML5, CSS3, JavaScript, Marked.js |
| **Deployment & Packaging** | Docker, Render, setuptools |

---

## 📂 Repository Structure

```text
.
├── app.py                 # FastAPI routes and web-server entry point
├── backend.py             # LangGraph agent, memory, reranking, and generation
├── store_index.py         # PDF ingestion and Pinecone document indexing script
├── tools/
│   └── retrieval.py       # Dense/sparse Pinecone hybrid retrieval
├── src/
│   ├── helper.py          # PDF loading, chunking, and embedding helpers
│   └── prompt.py          # Grounded clinical prompt templates
├── templates/
│   └── index.html         # Main chat interface
├── static/
│   ├── app.js             # Chat interactions and source drawer rendering
│   └── styles.css         # Application styling
├── data/
│   └── Medical_book.pdf   # Source medical knowledge document
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container configuration
├── setup.py               # Python package metadata
└── LICENSE                # MIT license
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python **3.11** or newer
- API keys for **Pinecone**, **Groq**, and **Cohere**
- *(Optional)* **LangSmith** API key for tracing and cost/latency benchmarking

### 1. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the repository root (excluded from Git via `.gitignore`):

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
GROQ_APIKEY=your_groq_api_key
CO_API_KEY=your_cohere_api_key

# Optional: LangSmith Observability
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=medical-ai-agent
```

### 3. Pinecone Index Setup

The retrieval module expects the following two Pinecone indexes (AWS `us-east-1` serverless):

| Index Name | Type | Configuration |
| :--- | :--- | :--- |
| `medical-ai-agent` | Dense Vector Index | `384` dimensions, `cosine` similarity |
| `medrag-sparse` | Sparse Vector Index | Pinecone sparse embeddings |

> [!NOTE]
> The reference ingestion script (`store_index.py`) defaults to an index name of `medicalbot`. Before running `python store_index.py`, update the index name to `medical-ai-agent` and ensure your corresponding `medrag-sparse` index is created so it matches `tools/retrieval.py`.

---

## 🚀 Running the Application

### Locally with Python
```bash
python app.py
# Or via Uvicorn:
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
- **App UI:** `http://127.0.0.1:8000`
- **Health Check:** `http://127.0.0.1:8000/health`

### With Docker
```bash
docker build -t medibot-genai-app .
docker run --env-file .env -p 8000:8000 medibot-genai-app
```
Open `http://localhost:8000` in your browser.

---

## 📡 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the MedRAG web interface |
| `GET` | `/health` | Returns `{"success": "True"}` for liveness checks |
| `POST` | `/chat` | Sends a clinical query to the LangGraph RAG agent |

**Example `POST /chat` Request:**
```json
{
  "query": "What are the contraindications for beta-blockers?"
}
```

**Example Response:**
```json
{
  "answer": "Beta-blockers are generally contraindicated in patients with...",
  "sources": [
    {
      "title": "Medical_book.pdf",
      "source": "data/Medical_book.pdf",
      "page": 142
    }
  ]
}
```

---

## 📝 Development Notes & Security

- **Active UI:** `templates/index.html` is the active interface (`templates/chat.html` is a legacy template).
- **Session State:** The current implementation uses a fixed in-memory session ID, meaning conversation history is shared across requests in a single running process.
- **Testing:** `test.py` is an ad-hoc script for running sample agent queries rather than an automated test suite.
- **Security:** Never commit `.env` files or API keys to source control, and avoid exposing raw upstream provider errors to end users.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).