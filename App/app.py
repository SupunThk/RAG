from fastapi import FastAPI,HTTPException,File,Form,UploadFile,Depends
from contextlib import asynccontextmanager
from storage3.exceptions import StorageApiError
from .rag_pipeline import Rag
from App.scheamas import createQuestion,questionResponse
from sqlalchemy.ext.asyncio import AsyncSession
from App.db import create_all_tables,get_async_session,SourceDocument
from supabase import acreate_client
import os
from dotenv import load_dotenv
load_dotenv()

MAX_SIZE = 20 * 1024 * 1024  # 20 MB
BUCKET = "PDFS"

@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_all_tables()
    app.state.supabase = await acreate_client(
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    )

    app.state.rag = Rag()
    app.state.rag.run()
    yield

app = FastAPI(lifespan=lifespan)


@app.post("/get_answer/")
def get_answer(question:createQuestion) -> questionResponse:
    return questionResponse(question=question.question,answer=app.state.rag.get_answer(question.question))

@app.post("/upload_pdf")
async def uplaod_pdf(
    
    file:UploadFile = File(...),
    session:AsyncSession = Depends(get_async_session)
    ):

    data = await file.read()

    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a PDF")
    if len(data) > MAX_SIZE:
        raise HTTPException(400, "File is too large")

    path = f"supun/{file.filename}.pdf"
    try:
        await app.state.supabase.storage.from_(BUCKET).upload(
            path,
            data,
            {"content-type": "pdf"},
        )

        sourcedocumnet = SourceDocument(

        user_id = "supun",
        title = file.filename,
        storage_path = path,
        status = "processing"

        )
        session.add(sourcedocumnet)

        try:
            await session.commit()
            await session.refresh(sourcedocumnet)
        except Exception as e:
            await session.rollback()
            await app.state.storage.remove([path])
            raise HTTPException(500,"cloud not save the document")
        
    except StorageApiError as e:
        raise HTTPException(500,"upload failed")

    



