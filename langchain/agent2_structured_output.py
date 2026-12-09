import os
from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class Source(BaseModel):
    url: str = Field(description="The url of the source")


class AgentResponse(BaseModel):
    answer: str = Field(description="The answer to the question")
    souces: List[Source] = Field(description="The sources that the answer is for", default_factory=list)


load_dotenv()
API_KEY = os.environ.get("OPENAI_API_KEY")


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
    return "The weather is good"


def main():
    llm = ChatOpenAI(temperature=0, model="gpt-5-mini")
    tools = [search]
    agent = create_agent(llm, tools, response_format=AgentResponse)

    result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Budapest?")]})
    print(result)


if __name__ == "__main__":
    main()
