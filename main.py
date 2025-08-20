import os
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic_models import QueryInput, QueryResponse, DocumentInfo, DeleteFileRequest
from db_utils import insert_chat_history, get_chat_history, get_all_documents, insert_document_record, delete_document_record
from chroma_utils import index_document_to_chroma, delete_doc_from_chroma
from langgraph_agent import agent
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
import logging
import shutil
from utils import get_or_create_session_id, history_to_lc_messages, append_message
from langchain_utils import contextualise_chain
from fastapi.responses import StreamingResponse
import asyncio # Import asyncio for async operations

logging.basicConfig(filename='app.log', level=logging.INFO)
app = FastAPI()

# Load environment variables from .env file
load_dotenv(override=True)

@app.on_event("startup")
async def startup_event():
    """Initialize database tables and heavy components on startup"""
    # Initialize database tables
    from db_utils import create_chat_history, create_document_store
    await create_chat_history()
    await create_document_store()
    logging.info("Database tables initialized successfully")
    
    # Initialize heavy components to avoid user latency
    from tools import initialize_retriever
    from chroma_utils import initialize_embedding_function
    
    logging.info("Loading heavy components at startup...")
    await initialize_embedding_function()
    await initialize_retriever()
    logging.info("All heavy components loaded successfully - ready to serve users!")

@app.post("/chat") # response_model=QueryResponse will be handled by streaming
async def chat(query_input: QueryInput):
    """
    Main chat endpoint using the LangGraph agent with routing, RAG, and web search capabilities.
    """
    session_id = get_or_create_session_id(query_input.session_id)
    logging.info(f"Session ID: {session_id}, User Query: {query_input.question}, Model: {query_input.model.value}")

    try:
        # Convert chat history to LangChain messages
        chat_history = await get_chat_history(session_id) # Await the async function
        messages = history_to_lc_messages(chat_history)
        # Add current user message

        # 2. Generate a stand-alone question
        standalone_q = await contextualise_chain.ainvoke({ # Use ainvoke
            "chat_history": messages,
            "input": query_input.question,
        })

        messages = append_message(messages, HumanMessage(content=standalone_q))
        
        async def generate_response():
            full_answer = ""
            async for s in agent.astream({"messages": messages}):
                if "messages" in s:
                    # Extract the latest AI message content
                    last_message = next((m for m in reversed(s["messages"])
                                       if isinstance(m, AIMessage)), None)
                    if last_message:
                        # Only yield new content
                        new_content = last_message.content[len(full_answer):]
                        full_answer += new_content
                        yield new_content
            
            # Store the conversation after streaming is complete
            await insert_chat_history(session_id, query_input.question, full_answer, query_input.model.value)
            logging.info(f"Session ID: {session_id}, AI Response: {full_answer}")

        return StreamingResponse(generate_response(), media_type="text/event-stream")

    except Exception as e:
        logging.error(f"Error in chat: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

# Making upload-doc and list-docs async for consistency, assuming underlying operations can be made async later
@app.post("/upload-doc")
async def upload_and_index_document(file: UploadFile = File(...)):
    allowed_extensions = ['.pdf', '.docx', '.html']
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed types are: {', '.join(allowed_extensions)}")
    
    temp_file_path = f"temp_{file.filename}"
    
    try:
        # Save the uploaded file to a temporary file
        # Use asyncio.to_thread for blocking file I/O if not using aiofiles
        await asyncio.to_thread(shutil.copyfileobj, file.file, open(temp_file_path, "wb"))
        
        # insert_document_record and index_document_to_chroma are now async
        file_id = await insert_document_record(file.filename)
        success = await index_document_to_chroma(temp_file_path, file_id)
        
        if success:
            return {"message": f"File {file.filename} has been successfully uploaded and indexed.", "file_id": file_id}
        else:
            await delete_document_record(file_id)
            raise HTTPException(status_code=500, detail=f"Failed to index {file.filename}.")
    finally:
        if os.path.exists(temp_file_path):
            await asyncio.to_thread(os.remove, temp_file_path) # os.remove is still blocking

@app.get("/list-docs", response_model=list[DocumentInfo])
async def list_documents():
    # get_all_documents is now async
    return await get_all_documents()

@app.post("/delete-doc")
async def delete_document(request: DeleteFileRequest):
    # Delete from Chroma
    # delete_doc_from_chroma is now async
    chroma_delete_success = await delete_doc_from_chroma(request.file_id)

    if chroma_delete_success:
        # If successfully deleted from Chroma, delete from our database
        # delete_document_record is now async
        db_delete_success = await delete_document_record(request.file_id)
        if db_delete_success:
            return {"message": f"Successfully deleted document with file_id {request.file_id} from the system."}
        else:
            return {"error": f"Deleted from Chroma but failed to delete document with file_id {request.file_id} from the database."}
    else:
        return {"error": f"Failed to delete document with file_id {request.file_id} from Chroma."}