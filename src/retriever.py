from src.config import RETRIEVER_K

def get_retriever(vector_store, k=RETRIEVER_K):
    """
    Get a retriever from a vector store.
    """
    return vector_store.as_retriever(search_kwargs={"k": k})

