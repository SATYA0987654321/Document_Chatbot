# AI-Powered Document Question Answering System (RAG)

A practical, end-to-end Retrieval-Augmented Generation (RAG) web application built with Python, Flask, LangChain, FAISS, Sentence Transformers, PyPDF, and Bootstrap. Users can upload one or more PDF documents and ask natural-language questions whose answers are grounded strictly in the uploaded files, complete with document names and page numbers.

---

## 1. Problem Statement

Large Language Models (LLMs) are trained on general public data, so they cannot answer questions about private documents (such as company policies, personal study notes, or project reports) and may hallucinate plausible-sounding but incorrect facts.

This project solves that problem using **Retrieval-Augmented Generation (RAG)**:
- Instead of relying on the LLM's memory, the system searches the user's uploaded PDFs for the most relevant text passages.
- Only those retrieved passages are sent to the LLM as context, with strict instructions to answer solely from that context and say `"I could not find this information in the uploaded documents."` when the information is missing.

---

## 2. Features

- **Multi-PDF Upload & Validation**: Upload one or multiple `.pdf` files with type, empty-file, scanned/image-only detection, and file-size checks.
- **Automated Document Processing**: Extracts page-level text via `pypdf`, cleans whitespace while keeping paragraph breaks, splits text into overlapping chunks, and preserves `source` filename and `page` number metadata.
- **Semantic Vector Search with FAISS**: Generates 384-dimensional unit-normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` and stores them locally in a FAISS index.
- **Flexible LLM Support**:
  - **Google Gemini API** (`gemini-2.5-flash` via `langchain-google-genai`)
  - **Local Ollama** (e.g., `llama3.2`)
  - **Local HuggingFace Transformers** (e.g., `Qwen/Qwen2.5-0.5B-Instruct`, runs completely offline without paid API keys)
- **Grounded Answers & Citations**: Displays the generated answer along with the source PDF filename, page number, similarity score, text snippet, and retrieval/generation latency.
- **Clean Developer-Friendly Web UI**: Bootstrap 5 dashboard with document list, chat history, loading indicator, clear-chat button, clear-documents button, and error alerts.
- **Reproducible Evaluation Suite**: Measures retrieval Precision@K, Recall@K, MRR, latency, and ingestion speed on a labeled sample dataset, plus exports a human-review grading sheet.

---

## 3. Technologies Used

| Component | Technology |
| --- | --- |
| Backend Web Framework | Python, Flask |
| RAG Orchestration | LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-google-genai`) |
| Vector Database | FAISS (`faiss-cpu`) |
| Embedding Model | Sentence Transformers (`all-MiniLM-L6-v2`) |
| PDF Text Extraction | PyPDF (`pypdf`) |
| LLM Options | Google Gemini API, Ollama, or local HuggingFace `transformers` |
| Numerical Processing | NumPy |
| Frontend | HTML5, CSS3, Vanilla JavaScript, Bootstrap 5 |

---

## 4. How the RAG Architecture Works (Simple Explanation)

Think of RAG as an **open-book exam** for an AI model:

1. **Ingestion (Indexing) Pipeline**:
   - **Load**: `pypdf` reads each page of the uploaded PDF.
   - **Clean**: Extra spaces and redundant blank lines are removed.
   - **Chunk**: `RecursiveCharacterTextSplitter` splits pages into 500-character chunks with a 100-character overlap so sentences at boundaries are not cut off mid-thought. Each chunk keeps metadata (`source`, `page`, `chunk_id`).
   - **Embed**: `all-MiniLM-L6-v2` converts each chunk into a numerical vector capturing its semantic meaning.
   - **Store**: FAISS saves these vectors and their text/metadata locally in `vector_store/`.

2. **Query (Retrieval + Generation) Pipeline**:
   - **Embed Question**: The user's question is converted into a vector using the same embedding model.
   - **Retrieve**: FAISS compares the question vector against all stored chunk vectors and returns the top `K` (`4` by default) most similar chunks.
   - **Prompt Augmentation**: Those retrieved chunks (with their source and page tags) are placed into a structured prompt template that tells the LLM to answer *only* using the provided context.
   - **Generate & Cite**: The LLM produces a concise answer, and the UI displays the supporting source files, page numbers, and relevance scores underneath.

---

## 5. Project Structure

```text
Document_ChatBot/
├── app.py                        # Flask routes (/ , /upload, /ask, /documents, /clear)
├── config.py                     # Environment-based configuration and defaults
├── rag_pipeline.py               # PDF extraction, chunking, FAISS indexing, retrieval & LLM calls
├── requirements.txt              # Project dependencies
├── README.md                     # Documentation & evaluation report
├── .env.example                  # Sample environment variable template
├── .gitignore
├── templates/
│   └── index.html                # Bootstrap web interface
├── static/
│   ├── style.css                 # Clean layout styling
│   └── script.js                 # Fetch API calls, chat rendering, upload status
├── sample_docs/
│   ├── create_sample_pdfs.py     # Script that generates the sample PDFs
│   ├── company_remote_work_policy.pdf
│   └── ml_study_notes.pdf
├── evaluation/
│   ├── test_questions.json       # 11 test questions (9 answerable, 2 out-of-scope)
│   ├── evaluate.py               # Automated retrieval & latency evaluation script
│   └── results/
│       ├── evaluation_results.csv
│       ├── evaluation_summary.json
│       └── human_review_sheet.csv
├── tests/
│   └── test_app.py               # End-to-end Flask integration tests
├── uploads/                      # Temporary uploaded PDFs (gitignored)
└── vector_store/                 # Persisted FAISS index and document manifest (gitignored)
```

---

## 6. Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- Git / VS Code

### Step-by-Step Setup

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   Copy `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```

   Choose one of the three LLM modes in `.env`:

   - **Option A: Google Gemini API (Recommended for fast cloud inference)**
     ```env
     LLM_PROVIDER=gemini
     GEMINI_API_KEY=your_actual_gemini_api_key
     GEMINI_MODEL=gemini-2.5-flash
     ```
   - **Option B: Local Ollama (Free & offline if Ollama is installed)**
     ```env
     LLM_PROVIDER=ollama
     OLLAMA_BASE_URL=http://localhost:11434
     OLLAMA_MODEL=llama3.2
     ```
   - **Option C: Local HuggingFace Transformers (Zero external services or API keys)**
     ```env
     LLM_PROVIDER=local
     LOCAL_LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct
     ```

---

## 7. Running the Application

Start the Flask server:
```powershell
python app.py
```

Open your browser and go to:
```text
http://127.0.0.1:5000
```

1. Select one or more PDF files (for example, from `sample_docs/`) and click **Upload & Process PDFs**.
2. Wait for the green confirmation showing how many chunks were indexed.
3. Type a question in the chat box and click **Send**.

### Running Tests
```powershell
python tests\test_app.py
```

### Running the Evaluation Script
```powershell
python evaluation\evaluate.py
```

---

## 8. Screenshot

![Document QA System Dashboard](screenshots/dashboard_qa.png)

---

## 9. Evaluation Methodology & Actual Results

### Methodology
The evaluation script (`evaluation/evaluate.py`) runs the real `RAGPipeline` over two sample PDFs (`company_remote_work_policy.pdf` and `ml_study_notes.pdf`) and 11 test questions in `evaluation/test_questions.json` (9 answerable questions including paraphrased queries, and 2 out-of-scope unanswerable questions).

**Automated Metrics vs. Human Review**:
- **Automated measurements** (in `evaluation_results.csv` and `evaluation_summary.json`) compute exact retrieval Precision@K, Recall@K, MRR, ingestion time, retrieval latency, generation latency, and a basic keyword/source/refusal heuristic check.
- **Unanswerable questions** (`Q10`, `Q11`) have no ground-truth relevant chunks in the corpus, so Precision@K, Recall@K, and MRR are marked `N/A` rather than inventing numbers.
- **Answer quality** (correctness, relevance, faithfulness to the document, and citation accuracy) cannot be reliably scored by simple string matching alone, so the script also exports `evaluation/results/human_review_sheet.csv` for manual grading.

### Actual Measured Results

Run configuration: `LLM_PROVIDER=local` (`Qwen/Qwen2.5-0.5B-Instruct` on CPU), `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `CHUNK_SIZE=500`, `CHUNK_OVERLAP=100`, `TOP_K=4`.

| Metric | Measured Value |
| --- | --- |
| Number of PDFs Processed | 2 |
| Number of Text Chunks Generated | 13 |
| Total Document Processing Time | 0.2851 s |
| Retrieval Precision@4 (9 answerable Qs) | 0.3333 |
| Retrieval Recall@4 (9 answerable Qs) | 1.0000 |
| Mean Reciprocal Rank (MRR, 9 answerable Qs) | 0.9444 |
| Average Retrieval Time | 0.0585 s |
| Average Response Generation Time (CPU local LLM) | 26.4083 s |
| Average Total Response Time | 26.4668 s |
| Automated Answer/Refusal Checks Passed | 11 / 11 |

> **Why is Precision@4 = 0.3333 while Recall@4 = 1.0?**
> In this 13-chunk sample corpus, most questions only have 1 or 2 ground-truth relevant chunks. Because the retriever always fetches `K = 4` chunks, even when it finds 100% of the relevant chunks (Recall@4 = 1.0), the remaining 2–3 slots are filled with lower-ranked chunks, capping Precision@4 at `1/4 = 0.25` or `2/4 = 0.50`. Meanwhile, MRR = `0.9444` confirms that the relevant chunk ranked #1 for 8 of 9 answerable questions and #2 for 1 question (`Q8`).

---

## 10. Limitations & Future Improvements

- **Scanned / Image-Only PDFs**: `pypdf` extracts embedded text only; scanned PDFs return a clear error and would require OCR (e.g., Tesseract / EasyOCR) to index.
- **CPU Latency for Local LLMs**: Running a local Transformer model on CPU takes ~24–26 seconds per answer, whereas using the Gemini API or a GPU reduces generation latency to a couple of seconds.
- **Single-Turn QA**: Each question is answered independently from the retrieved chunks without multi-turn conversation memory rewriting.
- **Future Improvements**:
  - Add optional OCR fallback for scanned PDFs.
  - Add hybrid search (BM25 keyword search + FAISS dense retrieval) and a cross-encoder reranker to improve Precision@K on larger document sets.
  - Support deleting individual PDFs from the UI and streaming LLM responses token-by-token.
