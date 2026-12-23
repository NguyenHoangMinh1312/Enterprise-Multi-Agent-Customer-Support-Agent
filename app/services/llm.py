from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings


@lru_cache(maxsize=1)
def chat_model():
    """Initialize OpenAI client"""
    return ChatOpenAI(
        api_key=settings.openai_api_key, model=settings.openai_chat_model, temperature=1
    )


def respond(system: str, question: str):
    """Get the response from OpenAI model"""
    output = (
        chat_model()
        .invoke([SystemMessage(content=system), HumanMessage(content=question)])
        .content
    )
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return " ".join(
            x.get("text", "") for x in output if isinstance(x, dict)
        ).strip()
    return str(output)
