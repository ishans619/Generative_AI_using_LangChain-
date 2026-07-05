import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEndpoint

load_dotenv()

hf_token = os.getenv("HUGGINGFACE_API_TOKEN")
if not hf_token:
    raise RuntimeError("HGGINGFACE_API_TOKEN not set in .env file")

REPO_ID = "bigscience/bloomz-560m"

llm = HuggingFaceEndpoint(
    repo_id = REPO_ID,
    huggingfacehub_api_token = hf_token,
    max_new_tokens = 256,
    temperature = 0.5,
)

prompt = ChatPromptTemplate.from_template(
    "You are a helpful assistant. Answer the user's question clearly:\n\nQuestion:{user_input}\n\nAnswer:"
)

chain = prompt | llm | StrOutputParser

def ask_llm(user_input: str) -> str:
    """
    Call the hosted huggingface llm via langchain.
    """

    return chain.invoke({
        "user_input" : user_input
    })