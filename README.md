# Document RAG Assistant — Assignment Ready Project

## Use case
A **document knowledge assistant** for students, employees or teams who need answers from their own reports, manuals, policies and notes. It retrieves document passages before answering, reducing reliance on a standalone LLM's memory and making responses traceable to source files/pages.

## Features
- Streamlit question-answering interface
- PDF, TXT and DOCX ingestion
- LangChain `Document` objects and source/page/file-type metadata
- LangChain `RecursiveCharacterTextSplitter`; user-adjustable chunk size and overlap for experimentation
- Hugging Face sentence-transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- FAISS vector store with similarity retrieval (top 4 chunks)
- Qwen 2.5 0.5B Instruct local LLM (`Qwen/Qwen2.5-0.5B-Instruct`)
- LangChain `PromptTemplate`, context-grounded answer instruction and unknown-answer fallback
- Shows retrieved source chunks and metadata in the UI

## RAG architecture
1. User uploads PDF/TXT/DOCX files.
2. Loader extracts text and creates LangChain Documents with source/page metadata.
3. RecursiveCharacterTextSplitter creates overlapping chunks.
4. Hugging Face embedding model converts chunks into vectors.
5. FAISS stores vectors and supports similarity search.
6. User query is embedded and top-k relevant chunks are retrieved.
7. LangChain PromptTemplate inserts context and question into a grounding prompt.
8. Qwen generates a response; UI displays answer and retrieved source chunks.

See `docs/architecture.md` and `docs/architecture.png`.

## Setup — Windows
1. Install 64-bit Python 3.11.
2. Extract the ZIP.
3. Double-click `run_windows.bat` (or run `run_windows.ps1` in PowerShell).
4. First setup downloads Python packages and model weights from Hugging Face. Internet and disk space are required once. No Ollama installation is needed.
5. Open the Streamlit local URL shown, usually `http://localhost:8501`.
6. Upload documents, set chunk size/overlap, click **Load, split & index documents**, and ask questions.

## Models and components
- LLM: Qwen/Qwen2.5-0.5B-Instruct (Transformers, CPU inference)
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Vector store: FAISS (in-memory index for current session)
- UI: Streamlit
- Pipeline: LangChain Document, RecursiveCharacterTextSplitter, FAISS vector store, similarity search, PromptTemplate

## Chunking experiment
Compare settings such as:
- 400 chars / 50 overlap
- 700 chars / 100 overlap (default)
- 1000 chars / 150 overlap

Use the same questions and record whether retrieved chunks contain the answer, if context is truncated, and whether citations are correct. Smaller chunks can be precise but may lose surrounding context; larger chunks retain context but can retrieve less focused passages. These are hypotheses to test, not guaranteed results.

## Sample test questions
Use the included `sample_data/sample_knowledge_base.txt`:
1. What is retrieval-augmented generation?
2. What does the retriever do?
3. What is FAISS used for?
4. What is the difference between RAG and fine-tuning?
5. What is the office lunch menu? (expected: answer not found; app should say it cannot find it)

Record your actual outputs and retrieval observations in `docs/testing_results_template.md`. Do not claim tests passed until you run them.

## Limitations / blockers to document
- First run downloads model weights and packages; a large download may fail on slow/unstable connections.
- Qwen 0.5B is small and can produce weak/incorrect phrasing; verify generated answers against retrieved text.
- CPU generation can be slow.
- Scanned/image-only PDFs require OCR; this app extracts selectable text only.
- DOCX loader reads paragraph text, not complex tables/images.
- FAISS index exists in Streamlit session memory and is rebuilt after refresh/restart.
- Source page metadata is page-numbered for PDFs; TXT/DOCX show N/A.
- This is a prototype, not a production secure document service.

## Submission checklist
- [ ] Run app and test with your own relevant documents
- [ ] Capture screenshots of upload, indexed status, answer, and source chunk expander
- [ ] Fill in actual testing results and note retrieval failures
- [ ] Explain each stage of the RAG pipeline in your own words
- [ ] Create your own GitHub repository and upload source/docs/sample data
- [ ] Add your own use case motivation and collected documents
