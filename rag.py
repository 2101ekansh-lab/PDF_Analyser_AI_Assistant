# rag.py
from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from vector_store import load_vector_store
from prompts import get_rag_prompt

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain():
    db = load_vector_store()
    if db is None:
        return None

    retriever = db.as_retriever(search_kwargs={"k": 3})
    llm = Ollama(model="llama3", temperature=0.3)
    prompt = get_rag_prompt()

    # 1. This block fetches the documents first and stores them in the payload
    retriever_chain = RunnableParallel(
        {"context": retriever | format_docs, "question": RunnablePassthrough(), "source_docs": retriever}
    )

    # 2. Build the final LCEL chain
    # It takes the map above, formats the prompt, passes it to Llama, and extracts the string
    lcel_rag_chain = retriever_chain | {
        "answer": prompt | llm | StrOutputParser(),
        "source_docs": lambda x: x["source_docs"] # Passes the original source docs down to app.py
    }

    return lcel_rag_chain