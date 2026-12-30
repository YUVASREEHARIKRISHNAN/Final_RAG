import streamlit as st
import torch
import numpy as np
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForCausalLM

st.set_page_config(page_title="Document RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Document RAG Assistant")
st.caption("Local, source-aware document Q&A powered by LangChain, Qwen, Hugging Face embeddings and FAISS.")

LLM_ID = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_ID = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_embedder():
    return HuggingFaceEmbeddings(model_name=EMBED_ID,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True})

@st.cache_resource(show_spinner="Loading Qwen model (first run downloads it)...")
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    return tokenizer, model

def load_uploaded_file(upload):
    """Load PDF, TXT or DOCX into LangChain Documents with source/page metadata."""
    name = upload.name
    ext = name.lower().rsplit(".", 1)[-1]
    docs = []
    if ext == "pdf":
        reader = PdfReader(upload)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(page_content=text,
                    metadata={"source": name, "page": page_no, "file_type": "PDF"}))
    elif ext == "txt":
        text = upload.getvalue().decode("utf-8", errors="replace")
        if text.strip():
            docs.append(Document(page_content=text,
                metadata={"source": name, "page": "N/A", "file_type": "TXT"}))
    elif ext == "docx":
        doc = DocxDocument(upload)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if text.strip():
            docs.append(Document(page_content=text,
                metadata={"source": name, "page": "N/A", "file_type": "DOCX"}))
    return docs

def split_documents(docs, chunk_size, overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(docs)

def generate_answer(question, retrieved_docs, tokenizer, model):
    context = "\n\n".join(
        f"Source: {d.metadata.get('source','unknown')} | Page: {d.metadata.get('page','N/A')}\n{d.page_content}"
        for d in retrieved_docs)
    prompt_template = PromptTemplate.from_template(
        "You are a document-grounded assistant. Answer the question using ONLY the context.\n"
        "If the answer is not clearly present, say: 'I couldn't find that information in the uploaded documents.'\n"
        "Do not invent facts. After the answer, list the source file and page if available.\n\n"
        "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:")
    prompt = prompt_template.format(context=context, question=question)
    messages = [{"role":"user","content":prompt}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=250, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer.strip(), context

with st.sidebar:
    st.header("1. Upload knowledge sources")
    uploads = st.file_uploader("PDF, TXT or DOCX", type=["pdf","txt","docx"], accept_multiple_files=True)
    st.header("2. Chunking experiment")
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 700, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, 100, 25)
    if overlap >= chunk_size:
        st.warning("Overlap must be smaller than chunk size.")
    build = st.button("Load, split & index documents", type="primary",
        disabled=not uploads or overlap >= chunk_size)
    st.caption("Try different chunk sizes/overlap and compare which source chunks answer your questions best.")

if "history" not in st.session_state: st.session_state.history=[]
if "vectorstore" not in st.session_state: st.session_state.vectorstore=None
if "chunk_count" not in st.session_state: st.session_state.chunk_count=0

if build:
    with st.spinner("Loading documents with LangChain-compatible Document objects, splitting and embedding..."):
        raw_docs=[]
        for upload in uploads:
            try: raw_docs.extend(load_uploaded_file(upload))
            except Exception as e: st.error(f"Could not read {upload.name}: {e}")
        chunks=split_documents(raw_docs, chunk_size, overlap)
        if not chunks:
            st.error("No readable text found. Scanned PDFs need OCR before uploading.")
        else:
            embedder=load_embedder()
            st.session_state.vectorstore=FAISS.from_documents(chunks, embedder)
            st.session_state.chunk_count=len(chunks)
            st.session_state.history=[]
            st.success(f"Indexed {len(raw_docs)} source pages/documents into {len(chunks)} chunks.")

if st.session_state.vectorstore is None:
    st.info("Upload documents in the sidebar and click **Load, split & index documents**.")
else:
    st.success(f"Knowledge base ready: {st.session_state.chunk_count} chunks indexed in FAISS.")
    for item in st.session_state.history:
        with st.chat_message(item["role"]): st.markdown(item["content"])
    question=st.chat_input("Ask a question answered by your uploaded documents...")
    if question:
        st.session_state.history.append({"role":"user","content":question})
        with st.chat_message("user"): st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating a grounded answer..."):
                docs=st.session_state.vectorstore.similarity_search(question,k=4)
                tokenizer,model=load_llm()
                answer,context=generate_answer(question,docs,tokenizer,model)
                st.markdown(answer)
                with st.expander("Retrieved source chunks (retrieval transparency)"):
                    for d in docs:
                        st.markdown(f"**{d.metadata.get('source')} — page {d.metadata.get('page','N/A')}**")
                        st.write(d.page_content)
        st.session_state.history.append({"role":"assistant","content":answer})
