import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader

def load_documents_from_path(path):
    """
    Load documents from a file or directory path.
    Supports .txt and .pdf files.
    """
    if os.path.isdir(path):
        loader = DirectoryLoader(path, glob="**/*.txt", loader_cls=TextLoader)
    elif os.path.isfile(path):
        if path.endswith(".txt"):
            loader = TextLoader(path)
        elif path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            raise ValueError(f"Unsupported file type: {path}")
    else:
        raise ValueError(f"Invalid path: {path}")
    
    return loader.load()

