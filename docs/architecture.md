# Architecture

```mermaid
flowchart TD
  A[Upload PDF / TXT / DOCX] --> B[Document loaders and text extraction]
  B --> C[LangChain Documents + source/page metadata]
  C --> D[RecursiveCharacterTextSplitter]
  D --> E[Hugging Face embedding model]
  E --> F[(FAISS vector index)]
  G[User question] --> H[Query embedding / similarity search]
  F --> H
  H --> I[Top-k relevant chunks + source metadata]
  I --> J[LangChain PromptTemplate with context and question]
  J --> K[Qwen 2.5 0.5B Instruct]
  K --> L[Grounded answer + source chunk display]
  L --> M[Streamlit chat interface]
```

## Data flow
Document chunks are embedded and indexed when the user presses the processing button. Each query uses FAISS similarity search to select up to four chunks. The selected chunk text and its source/page metadata are added to a LangChain prompt. Qwen generates an answer, while the interface exposes retrieved passages so the user can inspect the evidence.
