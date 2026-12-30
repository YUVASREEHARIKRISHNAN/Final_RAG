from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def test_splitter_creates_chunks():
    docs = [Document(page_content=("This is a sample sentence. " * 100),
                     metadata={"source":"sample.txt"})]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all(c.metadata["source"] == "sample.txt" for c in chunks)
