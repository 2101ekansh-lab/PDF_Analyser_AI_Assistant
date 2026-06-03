# prompts.py
from langchain_core.prompts import ChatPromptTemplate

def get_rag_prompt():
    """
    Defines a clear, structured prompt template for the RAG workflow.
    """
    system_instruction = (
        "You are an expert AI document assistant.\n"
        "Analyze the provided text context carefully to answer the user's question.\n"
        "If the answer cannot be confidently derived from the context, respond with: "
        "'I cannot find the answer in the provided document.'\n\n"
        "Context:\n{context}"
    )
    
    return ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{question}")
    ])