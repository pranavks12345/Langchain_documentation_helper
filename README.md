# LangChain Documentation Helper

**A retrieval-augmented generation (RAG) starter.** It loads a document, splits it into chunks, stores their embeddings in Pinecone, and then answers questions by retrieving the most relevant chunks and passing them to an LLM. The current example uses a Medium article on vector databases.

## How it works

1. **Ingest** (`intro-to-vector-dbs/ingestion.py`)
   - Loads `mediumblog1.txt` with LangChain's `TextLoader`.
   - Splits the text into 1,000-character chunks.
   - Embeds each chunk with OpenAI embeddings.
   - Uploads the vectors to a Pinecone index.
2. **Query** (`intro-to-vector-dbs/main.py`)
   - Asks the LLM a question directly, for comparison.
   - Builds a retrieval chain over the Pinecone index using the `retrieval-qa-chat` prompt from LangChain Hub.
   - Prints the answer, grounded in the retrieved chunks.

## Setup

Requires Python 3.12 and [pipenv](https://pipenv.pypa.io/).

```bash
cd intro-to-vector-dbs
pipenv install
```

Create a `.env` file in `intro-to-vector-dbs/`:

```bash
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
INDEX_NAME=your_pinecone_index_name
```

Before running ingestion, update the file path in `ingestion.py` so it points to `mediumblog1.txt` on your machine. The path in the repo is a local macOS path.

## Usage

```bash
python ingestion.py   # load the document into Pinecone
python main.py        # ask a question and get a retrieved answer
```

## Tech stack

Python, LangChain, OpenAI (embeddings and chat), Pinecone, LangChain Hub, Pipenv

## Author

Pranav Kumarsubha · [LinkedIn](https://linkedin.com/in/pranav-kumarsubha) · [GitHub](https://github.com/pranavks12345)
