# RAG Implementation - Document Question Answering System

A Retrieval-Augmented Generation (RAG) system that enables intelligent question-answering from web content using LangChain, ChromaDB, and Groq's LLM.

## Overview

This project implements a complete RAG pipeline that:
- Loads content from web pages
- Splits documents into manageable chunks
- Generates embeddings using HuggingFace models
- Stores embeddings in ChromaDB vector database
- Retrieves relevant context for user queries
- Generates accurate answers using Groq's Llama 3.3 70B model

## Features

- **Web Content Extraction**: Automatically scrapes and processes web pages
- **Smart Document Chunking**: Splits text with configurable size and overlap
- **Semantic Search**: Uses vector embeddings for intelligent content retrieval
- **Context-Aware Responses**: Generates answers grounded in retrieved documents
- **Debug Mode**: Includes chain with prompt inspection capability
- **Efficient Storage**: Utilizes ChromaDB for fast vector similarity search

## Prerequisites

- Python 3.8 or higher
- Groq API key (get one from [Groq Console](https://console.groq.com))
- Internet connection for downloading models and web scraping

## Installation

Install the required packages:

```bash
pip install langchain langchainhub langchain-community chromadb langchain-groq
```

## Configuration

### Setting up the Groq API Key

**Important**: Never commit your API key directly to version control.

#### Option 1: Using Environment Variables (Recommended)

Set the environment variable before running the notebook:

**Linux/Mac:**
```bash
export GROQ_API_KEY="your_api_key_here"
```

**Windows (Command Prompt):**
```cmd
set GROQ_API_KEY=your_api_key_here
```

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY="your_api_key_here"
```

#### Option 2: Using a .env File

1. Create a `.env` file in the project root:
```bash
GROQ_API_KEY=your_api_key_here
```

2. Load it in your notebook (requires `python-dotenv`):
```python
from dotenv import load_dotenv
load_dotenv()
```

The notebook will automatically read the `GROQ_API_KEY` from your environment variables.

## Project Architecture

### 1. Document Loading
- Uses `WebBaseLoader` to fetch content from specified URLs
- Supports multiple web sources

### 2. Text Processing
- **RecursiveCharacterTextSplitter**: Breaks documents into chunks
  - Chunk size: 1000 characters
  - Chunk overlap: 200 characters (maintains context continuity)

### 3. Embedding Generation
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Converts text chunks into 384-dimensional vectors
- Captures semantic meaning of content

### 4. Vector Store
- **ChromaDB**: Lightweight, in-memory vector database
- Stores document chunks with their embeddings
- Enables fast similarity search

### 5. RAG Chain
The retrieval-augmented generation pipeline consists of:
- **Retriever**: Fetches relevant documents based on query
- **Prompt Template**: Structures context and question for the LLM
- **LLM**: Groq's Llama 3.3 70B model generates answers
- **Output Parser**: Extracts clean text responses

## Usage

### Basic RAG Chain

```python
rag_chain = (
    {"context": retriever | format_docs,
     "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

response = rag_chain.invoke("Your question here")
```

### Debug Mode

To inspect the prompts being sent to the LLM:

```python
rag_chain_with_print = (
    {"context": retriever | format_docs,
     "question": RunnablePassthrough()}
    | prompt
    | RunnableLambda(print_prompt)
    | model
    | StrOutputParser()
)

response = rag_chain_with_print.invoke("Your question here")
```

## Example Queries

The system can answer questions about the loaded web content:

```python
rag_chain.invoke("Are the recordings of the course available? For how long?")

rag_chain.invoke("What all projects are covered in the course?")

rag_chain.invoke("Are the certificates for the course provided?")
```

## Components Explained

### Document Formatting
```python
def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)
```
Converts list of document objects into a single string for the LLM.

### Retriever
```python
retriever = vectorstore.as_retriever()
```
Transforms the vector store into an active retrieval component that finds relevant documents.

### Prompt Template
Uses LangChain Hub's `rlm/rag-prompt` template, which structures the context and question appropriately for the LLM.

## How It Works

1. **Indexing Phase**:
   - Load web content
   - Split into chunks
   - Generate embeddings
   - Store in vector database

2. **Query Phase**:
   - User asks a question
   - System converts question to embedding
   - Retrieves most similar document chunks
   - Combines context with question
   - LLM generates answer based on context

## Customization

### Change the Data Source
```python
loader = WebBaseLoader(web_paths=["your_url_here"])
docs = loader.load()
```

### Adjust Chunk Size
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
```

### Use Different Embedding Model
```python
embedding = HuggingFaceEmbeddings(
    model_name="your_preferred_model"
)
```

### Change LLM Model
```python
model = ChatGroq(model='mixtral-8x7b-32768')
```

## Vector Store Inspection

Check the number of stored chunks:
```python
vectorstore._collection.count()
```

View all stored data:
```python
vectorstore._collection.get()
```

Retrieve specific chunks by ID:
```python
vectorstore._collection.get(
    ids=['chunk_id'],
    include=["embeddings", "documents"]
)
```

## Benefits of RAG

- **Accuracy**: Answers grounded in actual source documents
- **Up-to-date**: Can query current web content
- **Transparency**: Can trace answers back to source material
- **Cost-effective**: Avoids fine-tuning large models
- **Flexible**: Easy to update knowledge base

## Limitations

- Requires good quality source documents
- Answer quality depends on retrieval accuracy
- Context window limits how much information can be passed to LLM
- Web scraping may fail on dynamically rendered pages

## Troubleshooting

**Empty results**: Ensure the web content loaded correctly
```python
print(docs)
```

**API errors**: Verify your Groq API key is valid

**Poor retrieval**: Adjust chunk size or embedding model

**Slow performance**: Consider using a persistent ChromaDB instance

## Future Enhancements

- [ ] Support multiple document sources
- [ ] Add persistent vector storage
- [ ] Implement conversation memory
- [ ] Add source attribution in responses
- [ ] Create web interface using Streamlit
- [ ] Support PDF and other document formats
- [ ] Implement advanced retrieval strategies (MMR, similarity threshold)

## License

MIT License

## Acknowledgments

- LangChain for the RAG framework
- Groq for fast LLM inference
- HuggingFace for embedding models
- ChromaDB for vector storage

## Support

For issues or questions, please open an issue in the repository.

