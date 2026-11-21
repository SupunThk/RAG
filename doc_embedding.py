from dotenv import load_dotenv
import os
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

embedding_result = embeddings.embed_query("my name is supun")

print(embedding_result)

print(len(embedding_result))

