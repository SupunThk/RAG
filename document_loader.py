import os
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from langchain_community.document_loaders import (TextLoader,PyPDFLoader,UnstructuredPDFLoader)

path = Path("documents/")

def load_text():
    
    try:
        loader = TextLoader(path /"textfile.txt")
        documents = loader.load()

        for doc in documents:
            print(doc.page_content)
            print(doc.metadata)

    except Exception as E:
        print(f"something went wrong : {E}")

def load_pdf():

    try:
        loader = UnstructuredPDFLoader(path /"pdffile.pdf")
        documents = loader.load()
    
        for doc in documents:
            print(doc.page_content)
            print(doc.metadata)
    
    except Exception as E:
            print(f"something went wrong : {E}")
    
    
load_text()

load_pdf()



if __name__ == "__main__":
    load_text()