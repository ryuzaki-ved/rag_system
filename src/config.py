import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Data
DATA_PATH = "data"
VECTOR_STORE_PATH = "vector_store"

# Text Splitting
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval
RETRIEVER_K = 4

# Generation
LLM_MODEL_NAME = "text-davinci-003"
CHAIN_TYPE = "stuff"
