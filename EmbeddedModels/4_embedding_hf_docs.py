from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name = "sentence...")

docs = [
    "Delhi is the capital of India",
    "Lko is the capital of UP",
    "Paris is the capital of France"
]

vector = embedding.embed_query(docs)

print(str(vector))