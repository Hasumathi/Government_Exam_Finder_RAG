import numpy as np
from pypdf import PdfReader
from embeddings import create_embeddings

# Load PDF
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# Split text
def split_text(text, size=500):
    chunks = []
    for i in range(0, len(text), size):
        chunks.append(text[i:i+size])
    return chunks

# Build embeddings (no FAISS)
def build_index(chunks):
    embeddings = create_embeddings(chunks)
    return embeddings
