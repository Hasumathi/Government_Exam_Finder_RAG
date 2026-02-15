import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embeddings(text_list):
    vectors = model.encode(text_list)
    return np.array(vectors).astype("float32")
