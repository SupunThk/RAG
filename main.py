from dotenv import load_dotenv
import os
load_dotenv()

from langchain_core import __version__ as langchain_core
from langchain_google_genai import ChatGoogleGenerativeAI

print (f"langchain-core : {langchain_core}")

print (f"langchain_google_genai : {ChatGoogleGenerativeAI}")




def main():
    llm = ChatGoogleGenerativeAI(
        model = "gemini-3.8-flash",
        api_key = os.getenv("GEMINI_API_KEY")
    )
    response = llm.invoke("whats your name?")
    print(response)

if __name__ == "__main__":
    main()