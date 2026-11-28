import chromadb


client = chromadb.PersistentClient("./chroma_db/")

client.delete_collection("nomansland")