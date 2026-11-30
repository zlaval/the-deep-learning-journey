import os

from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("OPENAI_API_KEY")

def main():
    print("Welcome to the LangChain API")
    print(API_KEY)

if __name__ == "__main__":
    main()