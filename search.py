import chromadb
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import GoogleGenerativeAIEmbeddings
dbpath = "./chroma_db"
chroma_client = client = chromadb.PersistentClient(path=dbpath)

model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


collection_name = "testdb"

vs = Chroma(collection_name=collection_name , embedding_function=model , persist_directory=dbpath)


print(vs.similarity_search(query=["im not gay"],k=2,filter={"color"}))
print(vs.similarity_search_with_score(query="i like sky blue",k=3))



