from dotenv import load_dotenv
import os
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import chromadb
from langchain_community.document_loaders import (TextLoader,PyPDFLoader,UnstructuredPDFLoader,UnstructuredEPubLoader)
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel,Field
from typing import List
from chromadb.utils import embedding_functions
import re



class Rag():
    def __init__(self):
        self.dbPath = "./chroma_db"
        self.embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.Client = chromadb.PersistentClient(path=self.dbPath)

        self.prompt = ChatPromptTemplate.from_template(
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

        self.rag()

    def check_db(self,name):

        for col in self.Client.list_collections():
            if col.name == name:
                return True

        return False

    def get_chunks(self):

        splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                    separators=[
                        "\n* * *\n", "\n***\n", "\n\n\n", 
                        "\n\n",                            
                        "\n",                               
                        '."', '!"', '?"',                  
                        ". ", "! ", "? ",                  
                        "; ", ": ", ", ",                  
                        " ",                                
                        "",                                
                    ],
                    keep_separator="end",                   
                    add_start_index=True,
                )

        epubLoader = UnstructuredEPubLoader(file_path = "./documents/nomansland.epub")
        book = epubLoader.load()

        text = book[0].page_content

        document = Document(page_content=text,metadata = {"source":"nomansland"})

        chunks = splitter.split_documents([document])

        return chunks
        

    def create_kb(self):

        collection_name = "nomansland"

        db = self.check_db(collection_name)

        vectorStore = Chroma(
            embedding_function=self.embedding_model,
            client=self.Client,
            collection_name=collection_name
            )

        if not(db):
            chunks= self.get_chunks()
            ids = [f"{collection_name}-{i}" for i in range(len(chunks))]
            vectorStore.add_documents(chunks, ids=ids)

        return vectorStore


    def rag(self):
        vs = self.create_kb()
        vcRetriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 8})

        data = vs.get(include=["documents", "metadatas"])

        docs = [
        Document(page_content=t, metadata=m, id=i)
        for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]

        def tokenize(text: str) -> list[str]:
            return re.findall(r"\w+", text.lower())
        
        bm25Retriever = BM25Retriever.from_documents(documents=docs,k=8,preprocess_func=tokenize)

        ensembleRetriever = EnsembleRetriever(retrievers=[vcRetriever,bm25Retriever],weights=[0.5,0.5])

        llm = ChatGoogleGenerativeAI(
                model = os.getenv("CHAT_MODEL"),
                api_key = os.getenv("GEMINI_API_KEY")
            )

        def format_docs(docs):
            return "\n\n".join(
                f"[{d.metadata.get('source')}]\n{d.page_content}"
                for d in docs
            )

        ragchain = ({"context":ensembleRetriever | format_docs ,"question":RunnablePassthrough(),"source": lambda _:"no mans land"}
                    |self.prompt
                    |llm
                    |StrOutputParser())

        questions = [
        "What is Clive Draycott's rank?",                  
        "What strange object did they find near the crater?",      
        "How many prisoners were taken according to the Intelligence Summary?", 
        "What happens to the colonel in 'The Man-Trap'?",      
        "Who wins the Battle of Waterloo in this book?",           
        ]

        for q in questions:
            print(f"question : {q}\nanswer : {ragchain.invoke(q)}\n")
    

if __name__ == "__main__":
    Rag()

