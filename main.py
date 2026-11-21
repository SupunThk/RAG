from dotenv import load_dotenv
import os
load_dotenv()

from importlib.metadata import version
from langchain_google_genai import ChatGoogleGenerativeAI

print (f"langchain-core : {version("langchain-core")}")
print (f"langgraph : {version("langgraph")}")


def main():
    llm = ChatGoogleGenerativeAI(
        model = "gemini-3.8-flash",
        api_key = os.getenv("GEMINI_API_KEY"),
        temperature=1
    )
    response = llm.invoke("whats your name?")
    print(response)

if __name__ == "__main__":
    main()