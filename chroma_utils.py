import asyncio
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from typing import List
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings  # Correct import for Hugging Face

load_dotenv(override=True)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)

# Use the same embedding model as retriever_setup.py to avoid conflicts
model_name = "abhinand/MedEmbed-base-v0.1"

# Global variables for hybrid initialization approach
_embedding_function = None  # Will be initialized at startup (heavy)
_vectorstore = None  # Keep lazy (uses pre-loaded embedding function)

def get_embedding_function():
    """Get pre-initialized embedding function (loaded at startup)"""
    global _embedding_function
    if _embedding_function is None:
        raise RuntimeError("Embedding function not initialized. Call initialize_embedding_function() at startup.")
    return _embedding_function

def get_vectorstore():
    """Lazy initialization of vectorstore using pre-loaded embedding function"""
    global _vectorstore
    if _vectorstore is None:
        embedding_function = get_embedding_function()
        _vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embedding_function)
    return _vectorstore

async def initialize_embedding_function():
    """Initialize heavy embedding function at startup to avoid user latency"""
    global _embedding_function
    if _embedding_function is None:
        import asyncio
        # Run the heavy embedding model loading in a thread to avoid blocking startup
        _embedding_function = await asyncio.to_thread(HuggingFaceEmbeddings, model_name=model_name)
        print("✓ Embedding function initialized successfully at startup")

async def load_and_split_document(file_path: str) -> List[Document]:
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.docx'):
        loader = Docx2txtLoader(file_path)
    elif file_path.endswith('.html'):
        loader = UnstructuredHTMLLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")
    
    # Load documents in a thread to avoid blocking the event loop
    documents = await asyncio.to_thread(loader.load)
    # Split documents in a thread as it can be CPU-bound
    return await asyncio.to_thread(text_splitter.split_documents, documents)

async def index_document_to_chroma(file_path: str, file_id: int) -> bool:
    try:
        splits = await load_and_split_document(file_path)
        
        # Add metadata to each split
        for split in splits:
            split.metadata['file_id'] = file_id
        
        vectorstore = get_vectorstore()
        await vectorstore.aadd_documents(splits)
        # vectorstore.persist() # persist is synchronous, consider if needed and how to handle
        return True
    except Exception as e:
        print(f"Error indexing document: {e}") # Consider using logging here
        return False

async def delete_doc_from_chroma(file_id: int):
    try:
        vectorstore = get_vectorstore()
        # Use aget for asynchronous retrieval
        docs = await vectorstore.aget(where={"file_id": file_id})
        print(f"Found {len(docs['ids'])} document chunks for file_id {file_id}") # Consider using logging here
        
        if docs['ids']:
            # Use adelete for asynchronous deletion
            await vectorstore.adelete(ids=docs['ids'])
            print(f"Deleted {len(docs['ids'])} document chunks with file_id {file_id}") # Consider using logging here
        else:
            print(f"No document chunks found with file_id {file_id}") # Consider using logging here
        return True
    except Exception as e:
        print(f"Error deleting document with file_id {file_id} from Chroma: {str(e)}") # Consider using logging here
        return False