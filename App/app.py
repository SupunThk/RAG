from fastapi import FastAPI,HTTPException,File,Form,UploadFile,Depends
from contextlib import asynccontextmanager
from storage3.exceptions import StorageApiError
from .rag_pipeline import Rag
from App.scheamas import createQuestion,questionResponse,authRequest,authResponce
from sqlalchemy.ext.asyncio import AsyncSession
from App.db import create_all_tables,get_async_session,SourceDocument
from supabase import acreate_client, AsyncClientOptions
import httpx
from supabase_auth.errors import AuthApiError
from App.auth import get_current_user_id
import os
import uuid
from dotenv import load_dotenv

import asyncio
load_dotenv()

MAX_SIZE = 20 * 1024 * 1024  # 20 MB
BUCKET = "PDFS"


def make_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0", http2=True),
        timeout=15,
    )


async def make_anon_client():
    return await acreate_client(
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_ANON_KEY"),
        options=AsyncClientOptions(httpx_client=app.state.http),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_all_tables()
    app.state.http = make_http_client()
    app.state.supabase = await acreate_client(
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_SERVICE_ROLE_KEY"),
        options=AsyncClientOptions(httpx_client=make_http_client()),
    )
    app.state.rag = Rag()
    yield
    await app.state.http.aclose()

app = FastAPI(lifespan=lifespan)


@app.post("/get_answer/")
async def get_answer(
    question:createQuestion,
    user_id:uuid.UUID = Depends(get_current_user_id)
    ) -> questionResponse:
    answer = await app.state.rag.get_answer(app.state.ragchain,question.question)
    return questionResponse(question=question.question,answer=answer)

@app.post("/signUp")
async def sign_up(body:authRequest)-> authResponce:
    auth_client = await make_anon_client()
    try:
        res = await auth_client.auth.sign_up(
            {
                "email":body.email,
                "password":body.password
            }
        )
        return({
            "token":res.session.access_token if res.session else ""
        })
    except AuthApiError as e:
        raise HTTPException(status_code=e.status or 400, detail=e.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/login")
async def login(body:authRequest)-> authResponce:

    auth_client = await make_anon_client()
    try:
        res = await auth_client.auth.sign_in_with_password(
            {
                "email":body.email,
                "password":body.password
            }
        )
        return({
            "token":res.session.access_token 
        })
    except AuthApiError as e:
        raise HTTPException(status_code=e.status or 401, detail=e.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/upload_pdf")
async def uplaod_pdf(
    user_id:uuid.UUID = Depends(get_current_user_id),
    file:UploadFile = File(...),
    session:AsyncSession = Depends(get_async_session)
    ):

    data = await file.read()

    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a PDF")
    if len(data) > MAX_SIZE:
        raise HTTPException(400, "File is too large")

    filename = file.filename if file.filename.endswith(".pdf") else f"{file.filename}.pdf"
    path = f"{user_id}/{filename}"
    try:
        await app.state.supabase.storage.from_(BUCKET).upload(
            path,
            data,
            {"content-type": "pdf"},
        )

        sourcedocumnet = SourceDocument(

        user_id = user_id,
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
            await app.state.supabase.storage.from_(BUCKET).remove([path])
            raise HTTPException(500,"cloud not save the document")

        chunks = await asyncio.to_thread(
            app.state.rag.get_chunks,
            data,
            user_id,
            sourcedocumnet.id,
            filename=file.filename,
            )
        vectorStore = await app.state.rag.create_kb(chunks)
        app.state.ragchain = await app.state.rag.create_ragchain(vectorStore,user_id,sourcedocumnet.id)

    except StorageApiError as e:
        raise HTTPException(500,str(e))

    



