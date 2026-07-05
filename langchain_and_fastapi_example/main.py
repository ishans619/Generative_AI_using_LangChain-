from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llm_service import ask_llm

app = FastAPI(title = "FastAPI + langchain (Hugging Face) API")

class LLMRequest(BaseModel):
    prompt: str

class LLMResponse(BaseModel):
    answer: str


@app.get("/")
def read_root():
    return {"message" : "FastAPI + Langchain (Hugging Face) API is running"}

@app.post("/ask_llm", response_model = LLMResponse)
def ask_llm_endpoint(request: LLMRequest):
    try:
        answer = ask_llm(request.prompt)
        return LLMResponse(answer = answer)
    except Exception as e:
        raise HTTPException(status_code = 500, detail = f"LLM error: {str(e)}")



