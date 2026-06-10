from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    template = """
Summarize the paper "{paper_input}".

Style: {style_input}
Length: {length_input}

Requirements:
- Explain the core idea clearly.
- Include key mathematical details only if relevant.
- Add a simple analogy.
- Add a small code example only if it helps.
- If information is unavailable, say "Insufficient information available".
""",

input_variables=["paper_input", "style_input", "length_input"],
validate_template=True
)

template.save("template.json")