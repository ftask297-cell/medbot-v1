from langchain_tavily import TavilySearch
from langchain_core.tools import tool
# from chroma_utils import vectorstore
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# Import the function from your setup file
from retriever_setup import get_ensemble_retriever

# Global variables for hybrid initialization approach
_tavily = None  # Keep lazy (lightweight)
_retriever = None  # Will be initialized at startup (heavy)

def get_tavily():
    """Lazy initialization of Tavily search (lightweight component)"""
    global _tavily
    if _tavily is None:
        _tavily = TavilySearch(max_results=3, topic="general")
    return _tavily

def get_retriever():
    """Get pre-initialized retriever (loaded at startup)"""
    global _retriever
    if _retriever is None:
        raise RuntimeError("Retriever not initialized. Call initialize_retriever() at startup.")
    return _retriever

async def initialize_retriever():
    """Initialize heavy retriever component at startup to avoid user latency"""
    global _retriever
    if _retriever is None:
        import asyncio
        # Run the heavy retriever setup in a thread to avoid blocking startup
        _retriever = await asyncio.to_thread(get_ensemble_retriever)
        print("✓ Retriever initialized successfully at startup")

@tool
async def web_search_tool(query: str) -> str:
    """Up-to-date web info via Tavily"""
    try:
        tavily = get_tavily()
        result = await tavily.ainvoke({"query": query})

        # Extract and format the results from Tavily response
        if isinstance(result, dict) and 'results' in result:
            formatted_results = []
            for item in result['results']:
                title = item.get('title', 'No title')
                content = item.get('content', 'No content')
                url = item.get('url', '')
                formatted_results.append(f"Title: {title}\nContent: {content}\nURL: {url}")

            return "\n\n".join(formatted_results) if formatted_results else "No results found"
        else:
            return str(result)
    except Exception as e:
        return f"WEB_ERROR::{e}"

@tool
async def rag_search_tool(query: str) -> str:
    """Top-3 chunks from KB (empty string if none)"""
    try:
        retriever = get_retriever()
        docs = await retriever.ainvoke(query, k=5)
        return "\n\n".join(d.page_content for d in docs) if docs else ""
    except Exception as e:
        return f"RAG_ERROR::{e}"