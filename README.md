# DocuCite AI — Document Q&A with Citations (RAG System)

A full-stack Retrieval-Augmented Generation (RAG) web application that allows users to upload PDF documents and ask natural-language questions. Every response is grounded in the uploaded documents, displays exact source file and page citations, supports conversational follow-ups, and refuses to answer when supporting evidence is missing or weak.

---

## 1. High-Level System Architecture

Traditional Large Language Models (LLMs) rely on pre-trained memory, which can cause hallucinations when queried on unseen or private documents. This system separates **knowledge retrieval** from **answer synthesis** using a decoupled two-phase RAG pipeline:


[Phase 1: Offline Ingestion & Indexing — Local CPU]
PDF Upload ──► ingest.py (TOC Filtering + Page Extraction + Chunking)
                    │
                    ▼
             vector_store.py (all-MiniLM-L6-v2 Embeddings + ChromaDB)

[Phase 2: Online Retrieval & Grounded Generation]
User Query ──► rag_engine.py (Multi-Query Expansion)
                    │
                    ▼
             vector_store.py (Hybrid Cosine + Keyword Search + Neighbor Stitching)
                    │
                    ▼
             Guardrail Check (Cosine Distance <= 0.88) ──► Groq LLM (openai/gpt-oss-120b) ──► Cited Answer + Page Pills


### Key Architectural Choices
Decoupled Embeddings & LLM: Text embeddings run locally on CPU via sentence-transformers (all-MiniLM-L6-v2) with zero external API calls or rate limits, while answer synthesis runs on Groq's fast inference API (openai/gpt-oss-120b).

Hybrid Retrieval + Neighbor Stitching: Combines dense semantic cosine similarity with exact keyword boosting and pulls adjacent chunks across page boundaries so multi-page explanations remain intact.

Hallucination Guardrails: Enforces a calibrated cosine distance cutoff (MAX_DISTANCE_THRESHOLD = 0.88) and low-temperature (0.2) grounded prompting so out-of-domain questions trigger an immediate refusal instead of fabricated answers.

#### 2. Project Structure & Setup
Plaintext
doc-qa-rag/
├── sample_docs/          # Sample input PDFs for local testing
├── chroma_db/            # Persistent local ChromaDB vector storage
├── venv/                 # Isolated Python virtual environment
├── .env                  # Private API keys (excluded from version control)
├── requirements.txt      # Project dependencies
├── ingest.py             # Module 1: PDF extraction, TOC filtering & overlapping chunking
├── vector_store.py       # Module 2: Local embeddings, ChromaDB & hybrid deep search
├── rag_engine.py         # Module 3: Query expansion, guardrails & Groq LLM synthesis
├── app.py                # Module 4: Interactive Streamlit web interface
└── README.md             # Complete system & engineering documentation



##### Installation & Running Locally
Create and activate a Python virtual environment:

PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
Install dependencies:

PowerShell
pip install -r requirements.txt
Configure your API key in .env:

Code snippet
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
Launch the web application:

PowerShell
streamlit run app.py




### 3. Step-by-Step Module Breakdown

### Module 1: PDF Extraction, TOC Filtering & Chunking (ingest.py)
Page-by-Page Extraction (pymupdf): Reads each PDF page individually and attaches {"source": file_name, "page": page_number, "chunk_index": chunk_idx} metadata so every passage stays traceable to its exact page.

Table of Contents (TOC) Noise Filtering (is_table_of_contents): Automatically skips blank pages, scanned image-only pages without selectable text, and Table of Contents / List of Figures pages filled with dot leaders (..... or . . . .) so TOC headings do not hijack semantic search.

Semantic Overlapping Chunking (RecursiveCharacterTextSplitter):

chunk_size = 1200 characters: Retains complete paragraph-level ideas while staying focused for vector matching.

chunk_overlap = 250 characters: Repeats boundary text between consecutive chunks so facts spanning split edges are preserved.

Uses priority separators ["\n\n", "\n", ". ", " ", ""] to split at paragraph or sentence boundaries before breaking individual words.

### Module 2: Local Vector Embeddings & Hybrid Deep Search (vector_store.py)
Local Dense Embeddings (all-MiniLM-L6-v2): Converts text chunks into 384-dimensional vectors on CPU, avoiding cloud embedding API rate limits and enabling offline document indexing.

Persistent Vector Storage (ChromaDB): Stores vectors, text, and metadata on disk (./chroma_db) configured with Cosine Distance (hnsw:space: cosine).

Hybrid Re-Ranking (search_similar_chunks): Fetches a wider candidate pool from ChromaDB, filters by active PDF filename (source_filter), and applies a lexical keyword boost (-0.03 per matching query keyword) so both conceptual queries and exact entity/reference lookups rank accurately.

Multi-Query & Neighbor Page Stitching (search_deep_context): Merges results across expanded search queries, pulls adjacent chunks (cidx + 1 on the same page and c0 on the next page) for top matches, and sorts retrieved passages in natural page reading order.

### Module 3: Query Expansion, Guardrails & Grounded Synthesis (rag_engine.py)
Multi-Query Expansion (expand_user_query): Uses the LLM to generate 3 complementary search queries (core keywords, technical synonyms, and sub-concepts) from the user's prompt so questions phrased in casual language still match formal report terminology.

Cosine Distance Refusal Guardrail (MAX_DISTANCE_THRESHOLD = 0.88): Blocks queries whose best retrieved passage exceeds the distance threshold, returning "I couldn't find that information in the uploaded document." without wasting generation tokens.

Conversational Synthesis & Follow-Up Memory (ask_document): Passes recent conversation turns (chat_history[-4:]) and formats retrieved excerpts with [File: <name> | Page: <num>] headers, instructing openai/gpt-oss-120b (temperature = 0.2) to produce clear, natural-language answers with smooth inline citations.

Telemetry Logging: Records end-to-end latency (latency_ms), prompt_tokens, completion_tokens, and best_distance for every query.

### Module 4: Interactive Web Application (app.py)
Zero-Click Auto-Indexing: Automatically extracts, chunks, and indexes newly uploaded PDFs on drop while deduplicating previously indexed versions of the same file.

Guided Onboarding & Document Scoping: Displays one-click starter prompt buttons on empty chats and scopes queries to the active uploaded PDF (or across all uploaded documents).

Clean Citations & Developer Inspector: Renders compact source page pills (📄 Filename.pdf · Page X) beneath every answer and hides raw retrieved passages and latency/token telemetry inside an optional Advanced Settings toggle.

### 4. Key Concepts Demonstrated
Retrieval-Augmented Generation (RAG): Grounding LLM outputs in external private documents rather than parametric model weights.

Hybrid Search (Dense + Lexical): Combining vector cosine similarity with keyword overlap to improve recall on both semantic concepts and exact terms.

Context Window Engineering: Overlapping chunks, TOC filtering, query expansion, and neighbor-chunk stitching to prevent fragmented context.

Hallucination Mitigation: Pre-LLM distance thresholding, low-temperature decoding, and strict source-attribution prompting.