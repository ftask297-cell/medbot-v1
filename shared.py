from typing import TypedDict, List, Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
import os
from dotenv import load_dotenv
import logging

# Configure logging for this module
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()  # This loads the environment variables from the .env file

openai_api_key = os.getenv("OPENROUTER_API_KEY")
if openai_api_key:
    logging.info("OPENROUTER_API_KEY loaded successfully.")
else:
    logging.warning("OPENROUTER_API_KEY not found in environment variables.")

# model = "moonshotai/kimi-k2:free"
# model = "openai/gpt-oss-20b:free"
# model = "meta-llama/llama-3.1-8b-instruct"
# model = "openai/gpt-5-nano"
model = "mistralai/mistral-small-3.1-24b-instruct"
logging.info(f"Using LLM model: {model}")

# ── Pydantic schemas ─────────────────────────────────────────────────
class RouteDecision(BaseModel):
    route: Literal["rag", "answer", "end"]
    reply: str | None = Field(None, description="Filled only when route == 'end'")

class RagJudge(BaseModel):
    sufficient: bool

# ── LLM instances with structured output where needed ───────────────
router_llm = ChatOpenAI(model=model, temperature=0,openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=openai_api_key)\
             .with_structured_output(RouteDecision)
logging.info("router_llm initialized.")

judge_llm  = ChatOpenAI(model=model, temperature=0,openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=openai_api_key)\
             .with_structured_output(RagJudge)
logging.info("judge_llm initialized.")

answer_llm = ChatOpenAI(model=model, temperature=0.7,openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=openai_api_key)
logging.info("answer_llm initialized.")

# ── Shared state type ────────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]
    route:    Literal["rag", "answer", "end"]
    rag:      str
    web:      str