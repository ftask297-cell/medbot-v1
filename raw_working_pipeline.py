import os
import json
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFium2Loader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- Configuration Paths ---
chunks_file = r"chunks/semantic/med_document_chunks_semantic_complete.json"
faiss_index_path = r"embeddings/faiss_index_complete"
model_name = "abhinand/MedEmbed-base-v0.1" # Embedding model name

# -----------------------------------------------------------------------------
## Load Existing Chunks
# -----------------------------------------------------------------------------
print("⏳ Attempting to load existing chunks from JSON file...")
chunks_data = []
if os.path.exists(chunks_file):
    try:
        with open(chunks_file, 'r') as f:
            chunks_data = json.load(f)
        print(f"✅ Successfully loaded {len(chunks_data)} chunks from {chunks_file}.")
    except (json.JSONDecodeError, Exception) as e:
        print(f"❌ Error loading chunks from {chunks_file}: {e}")
        print("Please ensure the chunks file exists and is valid JSON.")
else:
    print(f"❌ Chunks file not found at {chunks_file}. Cannot proceed without chunks.")
    # You might want to exit or raise an error here if chunks are essential
    exit()

# Convert the chunk data into a list of LangChain Document objects
# This is necessary for BM25 retriever and for re-creating FAISS if needed
documents = []
if chunks_data:
    for chunk in tqdm(chunks_data, desc="Converting chunks to Document objects"):
        documents.append(Document(
            page_content=chunk['page_content'],
            metadata=chunk['metadata']
        ))
    print(f"✅ Converted {len(documents)} chunks into LangChain Document objects.")

# -----------------------------------------------------------------------------
## Load Existing FAISS Index
# -----------------------------------------------------------------------------
print("⏳ Attempting to load existing FAISS index...")
db = None
if os.path.exists(faiss_index_path) and os.listdir(faiss_index_path):
    try:
        # Re-instantiate the embeddings model, it's needed by FAISS.load_local
        embeddings_model = HuggingFaceEmbeddings(model_name=model_name)
        db = FAISS.load_local(faiss_index_path, embeddings_model, allow_dangerous_deserialization=True)
        print(f"✅ Successfully loaded FAISS index from {faiss_index_path}.")
    except Exception as e:
        print(f"❌ Error loading FAISS index from {faiss_index_path}: {e}")
        print("Attempting to re-create FAISS index from loaded chunks.")
        # Fallback: If loading fails, try to re-create from documents
        try:
            embeddings_model = HuggingFaceEmbeddings(model_name=model_name)
            db = FAISS.from_documents(documents, embeddings_model)
            db.save_local(faiss_index_path)
            print(f"✅ Re-created and saved FAISS index to {faiss_index_path}.")
        except Exception as e_recreate:
            print(f"❌ Failed to re-create FAISS index: {e_recreate}")
            print("Cannot proceed without a valid FAISS index.")
            exit()
else:
    print(f"❌ FAISS index not found at {faiss_index_path}. Creating a new one from loaded chunks.")
    if documents:
        try:
            embeddings_model = HuggingFaceEmbeddings(model_name=model_name)
            db = FAISS.from_documents(documents, embeddings_model)
            db.save_local(faiss_index_path)
            print(f"✅ Created and saved new FAISS index to {faiss_index_path}.")
        except Exception as e:
            print(f"❌ Error creating new FAISS index: {e}")
            print("Cannot proceed without a valid FAISS index.")
            exit()
    else:
        print("❌ No documents available to create FAISS index. Exiting.")
        exit()


# -----------------------------------------------------------------------------
## Retriever and RAG Chain Setup
# -----------------------------------------------------------------------------
print("\n--- Setting up Retrievers and RAG Chain ---")

# Create a BM25 keyword search retriever
print("⏳ Creating BM25 keyword search retriever...")
# Ensure 'documents' list is populated from loaded chunks for BM25
if documents:
    bm25_retriever = BM25Retriever.from_documents(documents)
    print("✅ BM25 retriever created.")
else:
    print("❌ Cannot create BM25 retriever: No documents available.")
    exit()

# Load the FAISS retriever from the saved index
print("⏳ Initializing FAISS retriever...")
faiss_retriever = db.as_retriever()
print("✅ FAISS retriever initialized.")

# Combine the FAISS and BM25 retrievers into an EnsembleRetriever
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.5, 0.5] # Assign equal weight to both retrievers
)
print("✅ Ensemble (Hybrid) retriever created.")

# Load a cross-encoder model for reranking
reranker_model_name = "BAAI/bge-reranker-base"
reranker = HuggingFaceCrossEncoder(model_name=reranker_model_name)
print(f"✅ Loaded reranker model: {reranker_model_name}.")

# Set your OpenRouter API key
os.environ["OPENROUTER_API_KEY"] = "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" # Replace with your actual key

# Initialize the LLM using OpenRouter (as a drop-in for OpenAI)
llm = ChatOpenAI(
    model="mistralai/mistral-7b-instruct",  # Use an OpenRouter model
    temperature=0.1,
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.environ["OPENROUTER_API_KEY"]
)
print("✅ LLM initialized with OpenRouter.")

# Define the RAG prompt template
prompt = ChatPromptTemplate.from_template("""
You are a trusted medical assistant.
Use ONLY the information provided in the context to answer the question.
Your answer must:
- Be concise and directly address the question.
- Include all key details from the context that are relevant.
- Avoid speculation or adding information not in the context.
- If the context does not contain the answer, respond with: "I don't know."

Context:
{context}

Question:
{input}

Answer:

""")

# Create the document combining chain
document_chain = create_stuff_documents_chain(llm, prompt)

# Create the retrieval chain with reranking
retrieval_chain = create_retrieval_chain(ensemble_retriever, document_chain)

print("✅ RAG chain with hybrid search and reranking created.")

# -----------------------------------------------------------------------------
## Test the Complete RAG Pipeline
# -----------------------------------------------------------------------------
print("\n--- Testing the RAG Pipeline ---")
question = "What are the common risk factors for cardiovascular disease?"
response = retrieval_chain.invoke({"input": question})

print(f"Question: {question}")
print(f"Answer: {response['answer']}")

# --- Code Added to Display Retrieved Documents ---
print("\n--- Retrieved Documents (Context) ---")
# The 'context' key holds a list of the documents that were retrieved.
retrieved_docs = response['context']
for i, doc in enumerate(retrieved_docs):
    print(f"\n--- Document {i+1} ---")
    print(doc.page_content)
    # You can also print metadata like the source
    print(f"Source: {doc.metadata.get('source', 'N/A')}")