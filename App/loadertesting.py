from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "pap.pdf"

loader = PyPDFLoader(str(PDF_PATH))

file = loader.load()

print(f"len file : {len(file)}")
print(f"len file : {file[0]}")

