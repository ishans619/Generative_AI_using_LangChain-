from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name = "sentence...")

text = "Delhi is the capital of India"

vector = embedding.embed_query(text)

print(str(vector))