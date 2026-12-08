# Local Library

Are RAGs still relevant?
GPT 6.2 allows at standard settings context of ca. 10^6 tokens. 
The RAG is still easily usable above this even with only 1024 dimensioanl embedding. 
The RAG is fully private and free without subscription (assuming private compute).

How small can a RAG-Tool be before it is useless? 

This fully locally running RAG-Tool running qwen models is desgined to test this.
For the implementation as it stands, Qwen3 4B model interprets natural-language questions and follow-ups, chooses semantic document searches, reads the retrieved passages, and answers with source references. Qwen3 Embedding 4B and embedded Qdrant embed the documents as well as the queries on every inference. 

My MAC reports peak memory usage of 3,14GB. This is practically exectuable for machines with at least 8GB of memory. 



## Start on this Mac

1. Use **Start.command** to start. Keep its Terminal window open.
2. Open **http://127.0.0.1:8766** if the browser does not open automatically. Port 8766 is fixed for this application
3. Choose **Try sample library**, or open **Your documents** and import your own files.
4. Once indexing finishes, ask a question. Click a source reference to inspect the original excerpt.



## First installation on another compatible machine

Install Python 3.11+ and [Ollama](https://ollama.com/download), then run **Setup.command** with internet access once. It installs the Python dependencies into `.venv/` and downloads these local models:

```sh
ollama pull qwen3:4b
ollama pull qwen3-embedding:4b
```

Setup needs about 5 GB for the two model downloads plus space for Python dependencies and your documents. Normal startup never installs packages or pulls models. Stop the app with Control+C in its Terminal window. Only one app instance should access its data directory.

##How it works

1. The chat model receives the current question and a bounded selection of recent conversation history.
2. The app searches first for substantive questions. Ollama returns a structured action to search, read more context around a match, answer with citations, or request a general-knowledge answer.
3. Python validates the action. It exposes no shell, arbitrary file, or internet tools.
4. Query text is embedded locally, and Qdrant searches the document vectors using cosine similarity.
5. Excerpts, document names, and locations return to the model. It can refine the query or request the surrounding section once when it needs more context. The expanded excerpt keeps the matched passage and stays within the answer's evidence budget.
6. If the retrieved passages cannot answer the question, the app says so and asks the local model for a general-knowledge reply using the current and recent user questions. In the same decision that selects this fallback, Qwen can turn thinking off for simple questions. Calculations, comparisons, and uncertain cases use thinking. If there is no decision to use, as with an empty library, thinking is enabled by default. General-knowledge replies have no document citations.

Each turn allows up to two searches, one context expansion, and one repair attempt per malformed response. Unknown source labels are removed and a warning is shown. Similarity scores indicate how closely text matches the query. Check the cited passages for factual support.

The model sees up to four recent messages, each bounded in length, plus a bounded set of excerpts. All messages remain saved and visible, but older/long conversations are not all sent to the model. A follow-up far back in history may need its subject restated.

## Chunking
Min. Tokens: 500
Max. Tokens: 1400

Chunking is done dynamically with approximately 10% overlap.
Chunks are preferred to end with: Sentences, Chapters, Full tables, etc. 
The detection of chunk ending is done with contextualization
See local_rag/chunking.py for details. 

## Embedding implementation

The implementation follows the [Qwen3 Embedding 4B model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B).

- The app requests 1,024 output dimensions from `qwen3-embedding:4b`. Maximal for this model. 
- Documents are embedded as ordinary text.
- Queries use `Instruct: Retrieve relevant document passages that answer the question.\nQuery: <question>`.
- The instruction is English; German document/question text remains German.
- Qdrant uses cosine similarity. The same embedding model is used on both sides.
- The embedding model's digest is recorded. A different model version is rejected until the library is removed/rebuilt, avoiding mixed embedding spaces.


On my 8 GB M2 Mac, the embedder runs on the CPU and processes one text per request using a 2,048-token context. Chat uses up to 4,096 context tokens. The embedder stays loaded across requests during import and is released when the import finishes. Chat and indexing run one at a time.

## Documents

Supported: PDF containing selectable text, UTF-8/Windows-1252 TXT, Markdown, and DOCX. Up to 100 MB per file and 200 MB per import; import a large collection in batches. Identical file contents are skipped. Files with the same name but different contents are retained as separate imports; remove superseded versions when appropriate.

PDF pages with no extracted text generate a warning. Scanned pages need local OCR before import. The app preserves cell boundaries in detected simple tables. Complex tables and reading order depend on the document's text extraction quality.


## Benchmarking


The [benchmark](benchmarks/README.md) contains a four-model comparison, the grading rubric, the synthetic corpus, and the runner.

## Project layout

```text
local_rag/app.py           Local HTTP API and browser boundary
local_rag/service.py       Imports and bounded model-directed retrieval
local_rag/ollama_local.py  Loopback-only Ollama embeddings and decisions
local_rag/documents.py     Text extraction and document structure
local_rag/chunking.py      Token limits, topic breaks, and section excerpts
local_rag/storage.py       Persistent Qdrant and SQLite storage
local_rag/static/          Browser interface, no external assets
examples/                 Fictional German sample documents
benchmarks/               Model comparison, grading and reproducible test cases
tests/                    Unit/integration tests and opt-in live test
```

