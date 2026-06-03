# 📚 Privacy-First Local PDF RAG Chatbot

An architecture-driven, fully local Retrieval-Augmented Generation (RAG) assistant that allows you to upload, index, and query PDF files right on your machine. Zero cloud dependencies, zero data leaks, and 100% data privacy.

Built using **Ollama (Llama 3)**, **LangChain Expression Language (LCEL)**, **Hugging Face Embeddings**, and **FAISS**, wrapped in an intuitive **Streamlit** conversational interface.

---

## ✨ Features

- **🔒 100% Local Processing:** Your data never leaves your computer. Ingestion, vectorization, and generation happen entirely on your hardware.
- **📑 Page-Level Citations:** Dynamically extracts and maps exact page numbers from your source documents so you can easily verify Llama's answers.
- **🏗️ Decoupled Micro-Architecture:** Clean code structure separating data ingestion (`pdfplumber`) from vector storage (`FAISS`), making it easy to swap databases or loaders.
- **⚡ Modern LCEL Implementation:** Uses LangChain Expression Language and parallel execution pipelines rather than rigid legacy wrappers.
- **💬 Conversational UI:** Beautiful chat history management handled natively through Streamlit session states.

---

## 🛠️ Tech Stack

- **Frontend Interface:** Streamlit
- **LLM Engine:** Ollama (Llama 3 / Llama 3.2)
- **Framework & Orchestration:** LangChain Core & Community (LCEL)
- **Text Vectorization:** Hugging Face Embeddings (`all-MiniLM-L6-v2`)
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **PDF Extraction Engine:** pdfplumber

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.9+ installed and **Ollama** running locally. Download Ollama from [ollama.com](https://ollama.com) and pull your model of choice:
```bash
ollama pull llama3