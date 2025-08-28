from langchain.chains import RetrievalQA
from langchain_openai import OpenAI
from src.config import LLM_MODEL_NAME, CHAIN_TYPE

def get_qa_chain(retriever, llm_model_name=LLM_MODEL_NAME, chain_type=CHAIN_TYPE):
    """
    Get a question-answering chain.
    """
    llm = OpenAI(model_name=llm_model_name)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type=chain_type,
        retriever=retriever,
        return_source_documents=True,
    )
    return qa_chain

