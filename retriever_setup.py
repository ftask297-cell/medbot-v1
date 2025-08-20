import os
import json
import logging
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFium2Loader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# Configure logging for this module
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_ensemble_retriever():
    """
    Sets up and returns an EnsembleRetriever composed of a BM25 and a FAISS retriever.

    Returns:
        EnsembleRetriever: The configured hybrid retriever, or None if setup fails.
    """
    # --- Configuration Paths ---
    chunks_file = r"chunks/semantic/med_document_chunks_semantic_complete.json"
    faiss_index_path = r"embeddings/faiss_index_complete"
    model_name = "abhinand/MedEmbed-base-v0.1"

    # -----------------------------------------------------------------------------
    ## Load Existing Chunks
    # -----------------------------------------------------------------------------
    logging.info("Attempting to load existing chunks from JSON file...")
    chunks_data = []
    if os.path.exists(chunks_file):
        try:
            with open(chunks_file, 'r') as f:
                chunks_data = json.load(f)
            logging.info(f"Successfully loaded {len(chunks_data)} chunks from {chunks_file}.")
        except (json.JSONDecodeError, Exception) as e:
            logging.error(f"Error loading chunks from {chunks_file}: {e}")
            return None
    else:
        logging.error(f"Chunks file not found at {chunks_file}. Cannot proceed.")
        return None

    # Convert the chunk data into a list of LangChain Document objects
    documents = []
    if chunks_data:
        for chunk in tqdm(chunks_data, desc="Converting chunks to Document objects"):
            documents.append(Document(
                page_content=chunk['page_content'],
                metadata=chunk['metadata']
            ))
        logging.info(f"Converted {len(documents)} chunks into LangChain Document objects.")
    else:
        logging.error("No documents found in chunks file.")
        return None

    # -----------------------------------------------------------------------------
    ## Load/Create FAISS Index
    # -----------------------------------------------------------------------------
    logging.info("Attempting to load existing FAISS index...")
    db = None
    embeddings_model = HuggingFaceEmbeddings(model_name=model_name)

    if os.path.exists(faiss_index_path) and os.listdir(faiss_index_path):
        try:
            db = FAISS.load_local(faiss_index_path, embeddings_model, allow_dangerous_deserialization=True)
            logging.info(f"Successfully loaded FAISS index from {faiss_index_path}.")
        except Exception as e:
            logging.error(f"Error loading FAISS index: {e}. Attempting to re-create.")
            try:
                db = FAISS.from_documents(documents, embeddings_model)
                db.save_local(faiss_index_path)
                logging.info(f"Re-created and saved FAISS index to {faiss_index_path}.")
            except Exception as e_recreate:
                logging.error(f"Failed to re-create FAISS index: {e_recreate}")
                return None
    else:
        logging.info(f"FAISS index not found. Creating a new one from loaded chunks.")
        try:
            db = FAISS.from_documents(documents, embeddings_model)
            db.save_local(faiss_index_path)
            logging.info(f"Created and saved new FAISS index to {faiss_index_path}.")
        except Exception as e:
            logging.error(f"Error creating new FAISS index: {e}")
            return None

    # -----------------------------------------------------------------------------
    ## Create and Return Retrievers
    # -----------------------------------------------------------------------------
    logging.info("Setting up Retrievers...")
    bm25_retriever = BM25Retriever.from_documents(documents)
    logging.info("BM25 retriever created.")

    faiss_retriever = db.as_retriever()
    logging.info("FAISS retriever initialized.")

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )
    logging.info("Ensemble (Hybrid) retriever created.")

    return ensemble_retriever