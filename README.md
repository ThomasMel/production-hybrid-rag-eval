# Local Production RAG Evaluation Engine
A modular, highly stable, and production-grade Retrieval-Augmented Generation (RAG) pipeline optimized for processing local financial and corporate reports.This engine is architected to prioritize local runtime stability, mathematical consistency, and predictable execution boundaries by wrapping inference layers sequentially and leveraging in-memory vector indexing.
## 🏗️ System Architecture
The pipeline processes unstructured text reports through an isolated, modular ingestion-to-generation pipeline:

1. Data Ingestion: Raw Report Assets
2. Text Splitting: Recursive Character Splitter (600 Character Limit, 100 Character Overlap)
3. Embedding Layer: Serialized Ollama API Wrapper (Sequential Enqueue with 0.1s delay)
4. Vector Indexing: In-Memory FAISS Matrix Configuration
5. Generation Layer: Qwen3:4b LLM (Configured at temperature=0.0)
### Design Decisions & Trade-offs
* FAISS Vector Matrix: Swapped out disk-bound storage engines (like ChromaDB) for an in-memory FAISS implementation. This explicitly circumvents native OS-level segmentation faults, multithreading runtime collisions, and database handle locking bottlenecks commonly encountered on Windows deployment environments.
* Serialized Inference Wrapper: Standard batch embeddings can easily cause local GPU/CPU thread exhaustion, leading to silent API aborts. This system overrides the base LangChain embedding layer to process chunks sequentially with an engineered cool-down delay (0.1s), guaranteeing deterministic data vectorization.
## 🛠️ Project Structure
```
production-hybrid-rag-eval/
├── .venv/                      # Isolated virtual environment
├── data/
│   └── company_report.txt      # Source text report asset
├── src/
│   ├── __pycache__/            # Local Python bytecode cache
│   ├── __init__.py             # Validates src directory as a Python package
│   ├── core.py                 # Holds chunking and custom sequential embedding logic
│   └── main.py                 # Orchestrates the core execution flow and LLM prompting
├── .gitignore                  # Prevents committing environment or local cache files
├── .python-version             # Tracks explicit local Python runtime version
├── pyproject.toml              # Modern dependency tracking file
├── README.md                   # System documentation
└── uv.lock                     # Fully resolved, reproducible dependency lockfile
```
## 🚀 Setup & Execution
### Prerequisites
Ollama Installed and running locally.Ensure the required text embedding model is pulled locally:ollama pull nomic-embed-textEnsure the generative LLM is pulled locally:ollama pull qwen3:4b
### Installation
This project utilizes `uv` for modern, reproducible Python package management. Install all required dependencies recorded in the configuration context:uv add langchain-ollama langchain-community langchain-core faiss-cpu langchain### Running the EngineExecute the modular pipeline orchestration layer directly from the root directory:uv run src/main.py
## 📊 Evaluation & Context Retrieval
The application evaluates unstructured inputs by tracking precise parameter sets:
* Chunk Layering: `RecursiveCharacterTextSplitter` configured at a strict limit of 600 characters with a 100-character overlap to keep complete semantic paragraphs whole.
* Generation Layer: Powered by `Qwen3:4b` utilizing a `temperature=0.0` matrix configuration to strictly ensure deterministic, non-hallucinatory financial extractions.