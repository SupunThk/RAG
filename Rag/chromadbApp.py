import chromadb
import os
from dotenv import load_dotenv
load_dotenv()
from chromadb.utils import embedding_functions

chroma_client = client = chromadb.PersistentClient(path="./chroma_db")

ef=embedding_functions.GoogleGeminiEmbeddingFunction(model_name="gemini-embedding-001")

collection_name = "testdb"

collection = chroma_client.get_or_create_collection(collection_name,embedding_function=ef)


collection.upsert(ids = ["1","2","3"],
                  documents=["my name is supun",
                             "im gay",
                             "i like red"]
                             )

query = "text2"

result = collection.query(
    query_texts=[query],
    n_results=3
)

emb = collection.get(ids=["1"], include=["embeddings"])["embeddings"][0]
print(emb)
print(len(emb)) 