import json

from langchain_groq import ChatGroq
from pydantic import BaseModel

from shared.config import Settings


def get_llm():
    settings = Settings()
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=settings.groq_api_key,
    )
    return llm


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:]
    return text.strip()


def groq_structured(system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    system = f"{system}\n\nReturn ONLY a JSON object matching this schema:\n{json.dumps(schema.model_json_schema())}"
    llm = get_llm().bind(response_format={"type": "json_object"})
    for _ in range(2):  # one retry on bad JSON
        resp = llm.invoke([("system", system), ("human", user)])
        try:
            return schema.model_validate_json(_strip_fences(str(resp.content)))
        except Exception:
            continue
    raise ValueError("LLM returned invalid JSON twice")