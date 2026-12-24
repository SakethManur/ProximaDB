<div align="center">

# proximaDB

**A from-scratch HNSW Vector Database & Local RAG Engine in Pure Python**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero-69f0ae?style=flat-square)](#)
[![Algorithms](https://img.shields.io/badge/Index-HNSW%20%7C%20KD--Tree%20%7C%20BruteForce-6c63ff?style=flat-square)](#algorithm-deep-dive)
[![RAG](https://img.shields.io/badge/RAG-Ollama%20Local%20LLM-00d9ff?style=flat-square)](https://ollama.com/)
[![License](https://img.shields.io/badge/License-MIT-b388ff?style=flat-square)](#license)

*Built by **Saketh Manur** (`manursaketh@gmail.com`) — exploring how production vector databases like Pinecone, Weaviate, Chroma, and Milvus work under the hood, with zero third-party Python dependencies.*

</div>

---

## Highlights

| Feature | Description |
|---|---|
| **3 Search Algorithms** | **HNSW**, **KD-Tree**, and **Brute Force** side-by-side — benchmark and compare latency live |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, and Manhattan distance |
| **16D Demo Space** | 20 pre-loaded semantic vectors across 4 categories (`cs`, `math`, `food`, `sports`) |
| **2D PCA Visualizer** | Interactive scatter plot projecting semantic clusters and query neighbors in real time |
| **Real Document Embeddings** | Paste any text → automatically chunked & embedded via Ollama `nomic-embed-text` (768D) |
| **Local RAG Pipeline** | Ask questions over your documents → HNSW retrieves top-K context → local LLM (`llama3.2`) answers |
| **Thread-Safe REST API** | Full CRUD, search, benchmark, graph inspection, and RAG endpoints |
| **Zero Dependencies** | 100% Python standard library (`http.server`, `urllib`, `heapq`, `json`, `threading`) |

---

## Architecture

```mermaid
flowchart LR
    A["Input Text / Query"] --> B["Ollama (nomic-embed-text)"]
    B -->|"768D Embedding"| C["HNSW Graph Index"]
    C -->|"Top-K Nearest Neighbors"| D["Retrieved Context Chunks"]
    D --> E["Ollama (llama3.2)"]
    E --> F["Grounded Answer"]
```

Under the hood, `main.py` separates the engine into clean, thread-safe components:

- **`BruteForce`** — $O(N \cdot d)$ exact linear scan baseline
- **`KDTree`** — $O(\log N)$ exact axis-aligned binary space partitioning (best for low dimensions)
- **`HNSW`** — $O(\log N)$ approximate multilayer navigable small-world graph (scales to high dimensions)
- **`VectorDB`** — unified thread-safe wrapper over all three indexes for the 16D demo dataset
- **`DocumentDB`** — HNSW + small-set BruteForce index for real Ollama document embeddings
- **`OllamaClient`** — lightweight HTTP client talking to `/api/tags`, `/api/embeddings`, and `/api/generate`
- **`ThreadingHTTPServer`** — concurrent REST server serving both the API and the interactive UI

---

## Quick Start

### Prerequisites

1. **Python 3.9+** — standard library only, no `pip install` required
2. **Git**
3. **Ollama** *(optional for Demo Vector Search; required for Document Embeddings & RAG)*

### 1. Clone the Repository

```powershell
git clone https://github.com/SakethManur/ProximaDB.git
cd ProximaDB
```

### 2. Pull Local AI Models *(Optional — for RAG)*

Download [Ollama](https://ollama.com), then pull the embedding and generation models:

```powershell
ollama pull nomic-embed-text   # ~274 MB embedding model
ollama pull llama3.2           # ~2 GB local LLM
ollama list                    # verify models are installed
```

> **Tip:** 8 GB RAM recommended for running Ollama locally. For faster CPU inference, see [Using a Smaller LLM](#use-a-smallerfaster-llm).

### 3. Launch proximaDB

**Terminal 1** — Start Ollama *(if not already running)*:

```powershell
ollama serve
```

**Terminal 2** — Start the proximaDB server:

```powershell
python main.py
```

```text
=== proximaDB Engine (Python) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser.

---

## Interactive Web UI

### Search Tab *(Demo Vectors)*
- Query concepts like `binary tree`, `sushi`, `basketball`, or `calculus`
- Switch between **HNSW**, **KD-Tree**, and **Brute Force** with **Cosine**, **Euclidean**, or **Manhattan** metrics
- Watch the 2D **PCA scatter plot** highlight the nearest semantic cluster and inspect the 16D query vector
- Click **Compare All Algos** to benchmark all three indexes side-by-side

### Documents Tab *(Real Embeddings)*
- Enter a title and paste lecture notes, docs, or articles
- Long text is automatically split into overlapping **250-word chunks** (30-word overlap)
- Each chunk is embedded via `nomic-embed-text` and indexed in `DocumentDB`

### Ask AI Tab *(Local RAG)*
- Ask natural-language questions against your inserted documents
- proximaDB embeds your question, retrieves the top-K closest chunks, and prompts `llama3.2`
- Click the **context chips** beneath an answer to inspect the exact source chunks and distances

---

## REST API Reference

Base URL: `http://localhost:8080`

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a 16D demo vector |
| `DELETE` | `/delete/:id` | Delete a demo vector by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare HNSW, KD-Tree, and Brute Force latency |
| `GET` | `/hnsw-info` | Inspect HNSW graph layers, nodes, and edges |
| `GET` | `/stats` | Database summary statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed, and index a document |
| `GET` | `/doc/list` | — | List all stored document chunks |
| `DELETE` | `/doc/delete/:id` | — | Delete a document chunk by ID |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve top-K matching chunks |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Full RAG pipeline (retrieve + generate) |
| `GET` | `/status` | — | Ollama availability and model status |

### Examples

```powershell
# K-NN vector search
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"

# Ask a question via RAG
curl -X POST http://localhost:8080/doc/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What is dynamic programming?","k":3}'
```

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)
Nodes are placed into a multilayer graph where each node is randomly assigned a maximum layer with exponentially decaying probability. Layer 0 holds every node; upper layers act as long-range express highways.

- **Insert:** Greedily descend from the top layer to the node's assigned layer, then run beam search (`ef_build=200`) down to layer 0, connecting bidirectionally to the `M` closest neighbors (`2M` on layer 0).
- **Search:** Greedily descend to layer 0, then expand the `ef` nearest candidates using a priority queue.
- **Why it wins:** Sub-linear $O(\log N)$ recall even in high-dimensional embedding spaces.

### KD-Tree (K-Dimensional Tree)
Recursively partitions space along cycling coordinate axes and prunes subtrees that cannot beat the current best distance. Exact and fast in low dimensions ($\le 20$D), but degrades toward brute force at 768D due to the curse of dimensionality.

---

## Running Tests

Run the unit and HTTP API integration test suite:

```powershell
python -m unittest test_vectordb.py -v
```

---

## Project Structure

```text
proximaDB/
├── main.py           # Engine (HNSW, KD-Tree, BruteForce), REST API & RAG pipeline
├── index.html        # Interactive dark-mode UI (PCA plot, benchmark, RAG chat)
├── test_vectordb.py  # Unit & HTTP API integration tests
├── README.md         # Documentation
└── .gitignore        # Git ignore rules
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Ollama: OFFLINE` in header | Start Ollama with `ollama serve` |
| First embedding is slow | Ollama is loading the model into memory — give it a minute |
| Port `8080` already in use | Run `python main.py --port 8081` or stop the conflicting process |
| LLM response takes 10–30s | Expected on laptop CPU with `llama3.2`; switch to `llama3.2:1b` below |

### Use a Smaller/Faster LLM

```powershell
ollama pull llama3.2:1b
```

Update `self.gen_model` in `OllamaClient` inside [main.py](main.py):

```python
self.gen_model = "llama3.2:1b"
```

---

## Author

**Saketh Manur** — [GitHub](https://github.com/SakethManur/ProximaDB) · `manursaketh@gmail.com`

## License

MIT — use, learn from, and build on it freely.
