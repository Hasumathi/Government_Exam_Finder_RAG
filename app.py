import streamlit as st
import numpy as np
import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

st.set_page_config(page_title="Government Exam Finder", layout="wide")

st.title("🇮🇳 Government Exam Finder (Offline RAG)")
st.markdown("Ask about eligibility, exams, salary, posts, syllabus, etc.")

# ---------------- LOAD PDF ----------------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text


# ---------------- SPLIT TEXT ----------------
def split_text(text, chunk_size=500):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


# ---------------- LOAD EMBEDDING MODEL ----------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def create_embeddings(text_list):
    model = load_embedding_model()
    vectors = model.encode(text_list, normalize_embeddings=True)
    return np.array(vectors).astype("float32")


# ---------------- PREPARE DATA ----------------
@st.cache_resource
def prepare():

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(BASE_DIR, "data", "government_exams.pdf")

    if not os.path.exists(pdf_path):
        st.error("❌ PDF file not found! Keep it inside 'data' folder.")
        st.stop()

    text = load_pdf(pdf_path)

    if not text.strip():
        st.error("❌ PDF is empty or unreadable.")
        st.stop()

    chunks = split_text(text)
    embeddings = create_embeddings(chunks)

    generator = pipeline(
        task="text-generation",
        model="google/flan-t5-small",
        max_length=256
    )

    return chunks, embeddings, generator


# Load everything
chunks, embeddings, gen = prepare()


# ---------------- USER QUERY ----------------
query = st.text_input("🔎 Ask about any government exam:")

if query:

    with st.spinner("Searching relevant information..."):

        q_vec = create_embeddings([query])

        scores = np.dot(embeddings, q_vec.T).flatten()
        top_indices = scores.argsort()[-3:][::-1]

        context = ""
        for i in top_indices:
            context += chunks[i] + "\n\n"

        prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

        result = gen(prompt)[0]["generated_text"]

    st.markdown("## 📝 Answer")
    st.write(result)

st.markdown("---")
st.caption("Built with Streamlit + SentenceTransformers + FLAN-T5")
