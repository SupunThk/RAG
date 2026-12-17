from dotenv import load_dotenv
load_dotenv()
import os

from collections.abc import AsyncGenerator
import uuid

from sqlalchemy import Column,String,DateTime,Text,ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession,create_async_engine,async_sessionmaker
from sqlalchemy.orm import DeclarativeBase,relationship

DATABASE_URL = os.getenv("SUPABASE_CONNECTION_URL")

engine = create_async_engine(DATABASE_URL)

async_sessionmaker = async_sessionmaker(engine,expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class SourceDocument(Base):
    __tablename__ = "SourceDocuments"
    id = Column(UUID(as_uuid=True),primary_key=True,default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True))
    title = Column(String)
    storage_path = Column(String)
    status = Column(String)

async def create_all_tables():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    

async def get_async_session() -> AsyncGenerator[AsyncSession,None]:
    async with async_sessionmaker() as session:
        yield session
