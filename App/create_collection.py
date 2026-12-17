from qdrant_client import models
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
load_dotenv()
client = QdrantClient(url=os.getenv("QDRANT_CLUSTER_URL"),api_key=os.getenv("QDRANT_API_KEY"))

COLLECTION_NAME = "RAG_CHUNKS"

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(
        size=3072,  # Match your Gemini embedding dimension
        distance=models.Distance.COSINE,
    ),
    hnsw_config=models.HnswConfigDiff(
        payload_m=16,  # Build HNSW links per tenant
        m=0,           # Disable the global graph
    ),
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="metadata.user_id",
    field_schema=models.KeywordIndexParams(
        type=models.KeywordIndexType.KEYWORD,
        is_tenant=True,
    ),
)


client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="metadata.doc_id",
    field_schema=models.PayloadSchemaType.KEYWORD,
)