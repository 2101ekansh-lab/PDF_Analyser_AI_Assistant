# vector_store.py
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = "vectorstore/db_faiss"

def get_embedding_model():
    """Initializes a local, lightweight Hugging Face embedding model."""
    # This downloads and runs the model locally on your machine via sentence-transformers
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def save_to_vector_store(docs):
    """Takes text chunks, embeds them via Hugging Face, and saves to FAISS."""
    embeddings = get_embedding_model()
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(DB_FAISS_PATH)
    return db

def load_vector_store():
    """Loads the local FAISS database if it exists."""
    if not os.path.exists(DB_FAISS_PATH):
        return None
    embeddings = get_embedding_model()
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)