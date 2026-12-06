from dotenv import load_dotenv
import os
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.document_loaders import (UnstructuredEPubLoader)
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langsmith import traceable
from qdrant_client.models import VectorParams, Distance
from pathlib import Path


import re

BASE_DIR = Path(__file__).resolve().parent


os.environ["LANGSMITH_TRACING"] = "true"

@traceable(name="Rag")
class Rag():
    def __init__(self):
        self.dbPath   = BASE_DIR / "qdRant"
        self.bookPath = BASE_DIR / "documents/nomansland.epub"
        self.embedding_model = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))
        self.Client = QdrantClient(path=str(self.dbPath))

        self.prompt = ChatPromptTemplate.from_template(
                """You are an expert on the book "{source}". Answer the reader's question
                using ONLY the passages from the book given below.
        
                Rules:
                - Use only facts from the passages. Do not use outside knowledge about this book.
                - If the passages do not contain the answer, say: "I couldn't find that in the book passages I have."
                - If passages disagree or the answer is uncertain, say so.
                - Keep the answer clear and short (2-6 sentences) unless the question asks for detail.
                - If the passages only partly answer the question, give what they showand say what is missing. Only say you couldn't find it if the passagescontain nothing relevant.
        
                Passages from the book:
                {context}
        
                Question: {question}
        
                Answer:"""
        )
    
    def run(self):
        self.rag()

    def check_db(self,name ):

        for col in [c.name for c in self.Client.get_collections().collections]:
            if col == name:
                return True

        return False

    def get_chunks(self):

        MAX_CHUNK_SIZE = 1500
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

        SementicSplitter = SemanticChunker(
            embeddings=self.embedding_model,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=90,
            min_chunk_size=400,
        )

        epubLoader = UnstructuredEPubLoader(file_path = str(self.bookPath))
        book = epubLoader.load()

        text = book[0].page_content

        document = Document(page_content=text,metadata = {"source":"nomansland"})

        chunks = SementicSplitter.split_documents([document])
        final_chunks = []
        for c in chunks:
            if len(c.page_content) > MAX_CHUNK_SIZE:
                final_chunks.extend(splitter.split_documents([c]))
            else:
                final_chunks.append(c)

        return final_chunks
        

    def create_kb(self):

        collection_name = "nomansland"

        if not self.Client.collection_exists(collection_name):
            self.Client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
    )

        VectorStore = QdrantVectorStore(
            embedding=self.embedding_model,
            client=self.Client,
            collection_name=collection_name
            )

        # Ingest if the collection is empty (e.g. a previous run created it but failed mid-ingestion)
        if self.Client.count(collection_name=collection_name, exact=True).count == 0:
            chunks= self.get_chunks()
            ids = [i for i in range(len(chunks))]
            VectorStore.add_documents(chunks, ids=ids)

        

        return VectorStore


    def get_all(self,client, collection_name):
        documents, metadatas, ids = [], [], []
        offset = None

        while True:
            points, offset = client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                ids.append(p.id)
                documents.append(p.payload.get("page_content"))
                metadatas.append(p.payload.get("metadata", {}))

            if offset is None:   # no more pages
                break

        return {"ids": ids, "documents": documents, "metadatas": metadatas}

    @traceable(name = "callMe")
    def rag(self):

        collection_name = "nomansland"
        vs = self.create_kb()
        vcRetriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 5})

        data = self.get_all(vs.client, collection_name)

        docs = [
        Document(page_content=t, metadata=m, id=i)
        for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        if not docs:
            raise RuntimeError(f"Qdrant collection '{collection_name}' is empty; ingestion did not store any chunks.")

        def tokenize(text: str) -> list[str]:
            return re.findall(r"\w+", text.lower())
        
        bm25Retriever = BM25Retriever.from_documents(documents=docs,k=5,preprocess_func=tokenize)

        ensembleRetriever = EnsembleRetriever(retrievers=[vcRetriever,bm25Retriever],weights=[0.5,0.5])

        llm = ChatGoogleGenerativeAI(
                model = os.getenv("CHAT_MODEL"),
                api_key = os.getenv("GEMINI_API_KEY"),
                thinking_budget=100
            )

        def format_docs(docs):
            return "\n\n".join(
                f"[{d.metadata.get('source')}]\n{d.page_content}"
                for d in docs
            )

        self.ragchain = ({"context":ensembleRetriever | format_docs ,"question":RunnablePassthrough(),"source": lambda _:"no mans land"}
                    |self.prompt
                    |llm
                            )

        # questions = [
        #  "What is Clive Draycott's rank?",           
        # # "What strange object did they find near the crater?",      
        # # "How many prisoners were taken according to the Intelligence Summary?", 
        # # "What happens to the colonel in 'The Man-Trap'?",      
        # # "Who wins the Battle of Waterloo in this book?",          
        #  ]

        # for q in questions:

        #     reply = self.ragchain.invoke(q)

        #     print(f"question : {q}\nanswer : {reply.content[0]["text"]}\nmetadata : {reply.usage_metadata}\n")

    @traceable(name="fastapi_answers")
    def get_answer(self,question):
        answer = self.ragchain.invoke(question)
        return answer.content

    

if __name__ == "__main__":
    Rag().run()

