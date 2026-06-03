# ingest.py
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def process_pdf_to_chunks(pdf_file_path: str):
    """
    Extracts text page-by-page using pdfplumber, stamps page numbers into 
    the metadata, chunks the text, and returns the chunk documents.
    """
    page_documents = []
    
    # 1. Read PDF page by page
    with pdfplumber.open(pdf_file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1): # start=1 makes it human-readable (Page 1, 2, 3...)
            text = page.extract_text()
            if text:
                # Create a Document for EACH page with custom metadata
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file_path,
                        "page": page_num  # Stamping the exact page number here!
                    }
                )
                page_documents.append(doc)
                
    if not page_documents:
        raise ValueError("The uploaded PDF contains no extractable text layers.")

    # 2. Handle Text Segmentation / Chunking
    # This splits the text but intelligently retains the unique metadata for each page chunk
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(page_documents)
    
    return docs