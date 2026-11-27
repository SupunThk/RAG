from dotenv import load_dotenv
import os
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import chromadb
from langchain_community.document_loaders import (TextLoader,PyPDFLoader,UnstructuredPDFLoader,UnstructuredEPubLoader)
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel,Field
from typing import List
from chromadb.utils import embedding_functions

embedding_model = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))


def create_kb():
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    epubLoader = UnstructuredEPubLoader(file_path = "./documents/nomansland.epub")
    book = epubLoader.load()

    text = book[0].page_content   

    document = Document(page_content=text,metadata = {"source":"nomansland"})

    chunks = splitter.split_documents([document])

    collection_name = "nomansland"


    vectorStore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="./chroma_db",
        collection_name=collection_name
        )

    return vectorStore

def rag():
    vs = create_kb()
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 8})

    llm = ChatGoogleGenerativeAI(
            model = os.getenv("CHAT_MODEL"),
            api_key = os.getenv("GEMINI_API_KEY")
        )

    prompt = ChatPromptTemplate.from_template(
        """You are an expert on the book "{source}". Answer the reader's question
    using ONLY the passages from the book given below.

    Rules:
    - Use only facts from the passages. Do not use outside knowledge about this book.
    - If the passages do not contain the answer, say: "I couldn't find that in the book passages I have."
    - If passages disagree or the answer is uncertain, say so.
    - Keep the answer clear and short (2-6 sentences) unless the question asks for detail.

    Passages from the book:
    {context}

    Question: {question}

    Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(
            f"[{d.metadata.get('source')}]\n{d.page_content}"
            for d in docs
        )

    ragchain = ({"context":retriever | format_docs ,"question":RunnablePassthrough(),"source": lambda _:"no mans land"}
                | prompt
                |llm
                |StrOutputParser())

    questions = ["What is the Divisional General's nickname in 'A Day of Peace'?"]

    print(ragchain.invoke(questions))



    

if __name__ == "__main__":
    rag()

