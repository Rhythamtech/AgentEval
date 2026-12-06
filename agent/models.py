import os

from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_openai import ChatOpenAI

load_dotenv()


model = os.getenv("OPENAI_MODEL")
if not model:
    raise ValueError("OPENAI_MODEL environment variable is not set")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set") 

model = ChatOpenAI(
    api_key=SecretStr(api_key),
    base_url=os.getenv("OPENAI_BASE_URL"),
    model=model,
    temperature=0
)
