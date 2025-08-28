# RAG Project

This project is a medium-sized, non-deployed Retrieval-Augmented Generation (RAG) project. It uses a professional structure to organize the code and data, and is designed to be configurable and extensible.

## Project Structure

- `data/`: Contains the raw data used for the RAG model.
- `notebooks/`: Contains Jupyter notebooks for experimentation and analysis.
- `src/`: Contains the source code for the RAG pipeline.
  - `config.py`: Centralized configuration for the project.
  - `data_loader.py`: Loads documents from various sources.
  - `text_processor.py`: Splits documents into chunks.
  - `vector_store.py`: Creates and manages the vector store.
  - `retriever.py`: Retrieves relevant documents from the vector store.
  - `generator.py`: Generates answers using the retrieved documents.
  - `main.py`: Main application to run the RAG pipeline.
- `vector_store/`: Directory where the FAISS vector store is saved.
- `requirements.txt`: Lists the Python dependencies for the project.
- `.env`: Configuration file for environment variables (e.g., API keys).

## Features

- **Configurable Pipeline:** Easily configure parameters such as chunk size, model names, and retrieval options in `src/config.py`.
- **Flexible Data Loading:** Load documents from single files or entire directories.
- **Vector Store Persistence:** The vector store is saved to disk to avoid re-computation on subsequent runs.
- **Command-Line Interface:** Run the RAG pipeline with various options using command-line arguments.
- **Logging:** Integrated logging for better insights into the pipeline's execution.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```
   OPENAI_API_KEY="your_api_key"
   ```

## Usage

### Running from the Command Line

You can run the RAG pipeline from the command line using `src/main.py`.

**Basic Usage:**
```bash
python src/main.py
```

**With a custom question:**
```bash
python src/main.py --question "What are the latest advancements in AI?"
```

**Showing source documents:**
```bash
python src/main.py --question "What is RAG?" --show-sources
```

**Using a different data source:**
```bash
python src/main.py --data-path "path/to/your/data"
```

**Forcing recreation of the vector store:**
```bash
python src/main.py --force-create
```

### Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--data-path` | `data` | Path to the data |
| `--chunk-size` | `1000` | Chunk size for text splitting |
| `--chunk-overlap` | `200` | Chunk overlap for text splitting |
| `--force-create` | `False` | Force creation of vector store |
| `--retriever-k` | `4` | Number of documents to retrieve |
| `--llm-model-name`| `text-davinci-003`| LLM model name |
| `--chain-type` | `stuff` | Chain type for QA |
| `--question` | `What is RAG?` | Question to ask |
| `--show-sources` | `False` | Show source documents |

### Experimentation

The `notebooks/experiment.ipynb` notebook provides an interactive environment to experiment with the RAG pipeline and its components.

