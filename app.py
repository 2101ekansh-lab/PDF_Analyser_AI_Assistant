# app.py
import os
import streamlit as st
from ingest import process_pdf_to_chunks  # Updated import function name
from vector_store import save_to_vector_store
from rag import get_rag_chain

TEMP_DIR = "temp_pdf_storage"
os.makedirs(TEMP_DIR, exist_ok=True)

st.set_page_config(page_title="Decoupled RAG Assistant", page_icon="🤗", layout="centered")
st.title("PDF Analyser and AI assistant")
st.write("Extract insights from your PDFs")

# Sidebar Interface Configuration
with st.sidebar:
    st.header("Document Operations")
    uploaded_file = st.file_uploader("Select a PDF document", type=["pdf"])
    
    if uploaded_file is not None:
        file_path = os.path.join(TEMP_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.info(f"Loaded: {uploaded_file.name}")
        
        if st.button("Process the document", type="primary"):
            with st.spinner("Extracting valuable Insights from your PDF..."):
                try:
                    # STEP 1: Extract chunks from the new independent ingest utility
                    chunks = process_pdf_to_chunks(file_path)
                    
                    # STEP 2: Pass those chunks into the vector store module manually
                    save_to_vector_store(chunks)
                    
                    st.success("Succesfully evaluated the PDF")
                    st.session_state.pdf_indexed = True
                except Exception as e:
                    st.error(f"Processing Error: {e}")

# Initialize state history features
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_indexed" not in st.session_state:
    st.session_state.pdf_indexed = False

# Render historical chats
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Chat interaction entry point 
if user_query := st.chat_input("Ask a question about your processed PDF:"):
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    if not st.session_state.pdf_indexed:
        with st.chat_message("assistant"):
            st.warning("Please index a document using the sidebar control before chatting.")
    else:
        # Query Engine Pipeline Execution block
        with st.chat_message("assistant"):
            with st.spinner("Extracting content segments..."):
                chain = get_rag_chain()
                
                if chain is not None:
                    try:
                        # 1. Invoke the chain (returns a dictionary now)
                        response = chain.invoke(user_query)
                        answer = response["answer"]
                        source_documents = response["source_docs"]
                        
                        # 2. Extract unique page numbers from metadata
                        pages = set() # Using a 'set' avoids showing duplicate page numbers
                        for doc in source_documents:
                            page_num = doc.metadata.get("page", "Unknown")
                            pages.add(page_num)
                        
                        # Sort pages for neat presentation (e.g., [2, 5])
                        sorted_pages = sorted(list(pages))
                        pages_string = ", ".join(str(p) for p in sorted_pages)
                        
                        # 3. Format the final output string with citations
                        final_response = f"{answer}\n\n**📑 Sources utilized:** Page(s) {pages_string}"
                        
                        # 4. Display in Streamlit and save to history
                        st.markdown(final_response)
                        st.session_state.messages.append({"role": "assistant", "content": final_response})
                        
                    except Exception as err:
                        st.error(f"LLM communication exception: {err}")
                else:
                    st.error("Vector database records missing. Please re-index your file source.")