import os
import argparse
import logging
from src.config import (
    OPENAI_API_KEY,
    DATA_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVER_K,
    LLM_MODEL_NAME,
    CHAIN_TYPE,
)
from src.data_loader import load_documents_from_path
from src.text_processor import split_text
from src.vector_store import get_vector_store
from src.retriever import get_retriever
from src.generator import get_qa_chain

logging.basicConfig(level=logging.INFO)

def main(args):
    """
    Main function to run the RAG pipeline.
    """
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    
    # Load documents
    logging.info(f"Loading documents from {args.data_path}")
    documents = load_documents_from_path(args.data_path)
    
    # Split text
    logging.info("Splitting text into chunks")
    chunks = split_text(documents, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    
    # Get vector store
    logging.info("Getting vector store")
    vector_store = get_vector_store(chunks, force_create=args.force_create)
    
    # Get retriever
    logging.info("Getting retriever")
    retriever = get_retriever(vector_store, k=args.retriever_k)
    
    # Get QA chain
    logging.info("Getting QA chain")
    qa_chain = get_qa_chain(retriever, llm_model_name=args.llm_model_name, chain_type=args.chain_type)
    
    # Ask a question
    logging.info(f"Asking question: {args.question}")
    result = qa_chain({"query": args.question})
    
    print("\nQuestion:", args.question)
    print("Answer:", result["result"])
    if args.show_sources:
        print("Source documents:")
        for doc in result["source_documents"]:
            print(f"- {doc.metadata['source']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Pipeline")
    parser.add_argument("--data-path", type=str, default=DATA_PATH, help="Path to the data")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="Chunk size for text splitting")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP, help="Chunk overlap for text splitting")
    parser.add_argument("--force-create", action="store_true", help="Force creation of vector store")
    parser.add_argument("--retriever-k", type=int, default=RETRIEVER_K, help="Number of documents to retrieve")
    parser.add_argument("--llm-model-name", type=str, default=LLM_MODEL_NAME, help="LLM model name")
    parser.add_argument("--chain-type", type=str, default=CHAIN_TYPE, help="Chain type for QA")
    parser.add_argument("--question", type=str, default="What is RAG?", help="Question to ask")
    parser.add_argument("--show-sources", action="store_true", help="Show source documents")
    
    args = parser.parse_args()
    main(args)

