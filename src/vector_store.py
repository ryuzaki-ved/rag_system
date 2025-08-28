import os
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from src.config import VECTOR_STORE_PATH

def get_vector_store(chunks=None, force_create=False):
    """
    Get a vector store, creating it if it doesn't exist.
    """
    if not os.path.exists(VECTOR_STORE_PATH) or force_create:
        if chunks is None:
            raise ValueError("Chunks must be provided to create a new vector store.")
        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(VECTOR_STORE_PATH)
    else:
        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.load_local(VECTOR_STORE_PATH, embeddings)
    return vector_store

