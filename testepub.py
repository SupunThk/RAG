from langchain_community.document_loaders import (UnstructuredEPubLoader)


epubLoader = UnstructuredEPubLoader(file_path = "./documents/trog.epub")
book = epubLoader.load()

print(book)