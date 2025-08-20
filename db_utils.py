import aiosqlite
from datetime import datetime

DB_NAME = "rag_app.db"

async def create_chat_history():
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute('''CREATE TABLE IF NOT EXISTS chat_history
                            (id INTEGER PRIMARY KEY AUTOINCREMENT,
                             session_id TEXT,
                             user_query TEXT,
                             gpt_response TEXT,
                             model TEXT,
                             created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        await conn.commit()

async def insert_chat_history(session_id, user_query, gpt_response, model):
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute('INSERT INTO chat_history (session_id, user_query, gpt_response, model) VALUES (?, ?, ?, ?)',
                           (session_id, user_query, gpt_response, model))
        await conn.commit()

async def get_chat_history(session_id):
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.cursor()
        await cursor.execute('SELECT user_query, gpt_response FROM chat_history WHERE session_id = ? ORDER BY created_at', (session_id,))
        messages = []
        async for row in cursor:
            messages.extend([
                {"role": "human", "content": row['user_query']},
                {"role": "ai", "content": row['gpt_response']}
            ])
        return messages

async def create_document_store():
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute('''CREATE TABLE IF NOT EXISTS document_store
                            (id INTEGER PRIMARY KEY AUTOINCREMENT,
                             filename TEXT,
                             upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        await conn.commit()

async def insert_document_record(filename):
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.cursor()
        await cursor.execute('INSERT INTO document_store (filename) VALUES (?)', (filename,))
        file_id = cursor.lastrowid
        await conn.commit()
        return file_id

async def delete_document_record(file_id):
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute('DELETE FROM document_store WHERE id = ?', (file_id,))
        await conn.commit()
        return True

async def get_all_documents():
    async with aiosqlite.connect(DB_NAME) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.cursor()
        await cursor.execute('SELECT id, filename, upload_timestamp FROM document_store ORDER BY upload_timestamp DESC')
        documents = await cursor.fetchall()
        return [dict(doc) for doc in documents]

# Initialize the database tables
# These should ideally be called once at application startup, e.g., in main.py's startup event
# For now, keep them as async functions that can be awaited.
# await create_chat_history()
# await create_document_store()