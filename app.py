from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

app = FastAPI(title="Local Pizza AI Agent")

# Initialize model
model = OllamaLLM(model="llama3.2")

# Prompt template
template = """You are an expert in answering questions about a pizza restaurant. 

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# Request schema
class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    # Retrieve top 5 relevant reviews
    reviews_docs = retriever.invoke(query.question)
    reviews_text = [doc.page_content for doc in reviews_docs]

    # Run the LLM chain
    result = chain.invoke({"reviews": reviews_text, "question": query.question})
    return {"answer": result}
from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory=".", html=True), name="static")