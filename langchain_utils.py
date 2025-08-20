from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import os 

from dotenv import load_dotenv

load_dotenv()  # This loads the environment variables from the .env file

openai_api_key = os.getenv("OPENROUTER_API_KEY")

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is. "
    "⟹ Return **only** the reformulated question (no explanations, no answers)."
)

CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


contextualise_chain = ( CONTEXT_PROMPT | ChatOpenAI(model_name="gpt-4.1-mini", temperature=0,openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=openai_api_key ) | StrOutputParser()).with_config(run_name="contextualise_chain")