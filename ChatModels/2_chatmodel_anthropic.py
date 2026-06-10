from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model = "", temperature = 1.2, max_tokens = 20)

result = model.invoke("What is the capital of India ?")

print(result)