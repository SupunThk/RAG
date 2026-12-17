from pathlib import Path
import io

from dotenv import load_dotenv
import pymupdf
import pymupdf4llm


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "pap.pdf"

with open(PDF_PATH,"rb") as f:
    pdf_bytes = f.read()

pdf_stream = io.BytesIO(pdf_bytes)

with pymupdf.open(stream= pdf_stream,filetype="pdf") as file:
    pages = pymupdf4llm.to_markdown(file, page_chunks=True)

for page in pages:
    print(page.get("text",""))

