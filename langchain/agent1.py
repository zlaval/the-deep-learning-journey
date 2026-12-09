import os

import tavily
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient
from langchain_tavily import TavilySearch

load_dotenv()
API_KEY = os.environ.get("OPENAI_API_KEY")

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool searches over internet
    Args:
        query: the query to search for
    Returns:
        the result
    """
    print(f"query = {query}")
    return tavily.search(query=query)


def main():

    llm = ChatOpenAI(temperature=0, model="gpt-5-mini")
    tools = [search,TavilySearch()]
    agent = create_agent(llm, tools)

    result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Budapest?")]})
    print(result)


if __name__ == "__main__":
    main()
