from fastapi import FastAPI
from contextlib import asynccontextmanager
from .rag_pipeline import Rag
from App.scheamas import createQuestion,questionResponse
from .databaseConfig import session


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = Rag()
    app.state.rag.run()
    yield

app = FastAPI(lifespan=lifespan)


@app.post("/get_answer/")
def get_answer(question:createQuestion) -> questionResponse:
    return questionResponse(question=question.question,answer=app.state.rag.get_answer(question.question))