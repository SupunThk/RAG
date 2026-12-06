from fastapi import FastAPI
from .rag_pipeline import Rag


app = FastAPI()

rag = Rag()
rag.run()

@app.get("/get_answer/{question}")
def get_answer(question:str):
    return {"answer" : rag.get_answer(question)}