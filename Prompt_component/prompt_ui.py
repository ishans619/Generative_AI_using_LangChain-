from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

load_dotenv()

model = ChatGoogleGenerativeAI(model = "gemini-2.5-flash", temperature = 0.2)

st.header("Research tool")

paper_input = st.selectbox("Select research paper name", ["Attention is all you need", "BERT: Pre-training of deep bidirectional transformers", "GPT-3: Language models are few-shot learners", "Diffusion models beat GANs on image synthesis"])

style_input = st.selectbox("Select explanation style", ["Beginner-friendly", "Technical", "Code-oriented", "Mathematica"])

length_input = st.selectbox("Select explanation lenght", ["short", "medium", "long"])

template = load_prompt("template.json")

prompt = template.invoke({
    "paper_input" : paper_input,
    "style_input" : style_input,
    "length_input" : length_input
})

if st.button("Summarize"):
    with st.spinner("Generating summary"):
        result = model.invoke(prompt)
        st.subheader("Summary")
        st.write(result.content)

    