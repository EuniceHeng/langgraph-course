from typing import Any, Dict

from dotenv import load_dotenv
from langchain.schema import Document
from langchain_tavily import TavilySearch

from graph.state import GraphState

# Load environment variables from .env file, including the Tavily API key
load_dotenv()

# Initialize the TavilySearch tool instance with a maximum of 3 results per query
web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")

    # Extract the user's question from the current graph state
    question = state["question"]

    # Check if documents already present in state; handle first-time routing properly
    if "documents" in state:
        documents = state["documents"]  # Use existing documents if present
    else:
        documents = None  # No documents present initially

    # Invoke TavilySearch with the question query to perform live web search
    tavily_results = web_search_tool.invoke({"query": question})["results"]

    # Concatenate content from all returned search results into a single string
    joined_tavily_result = "\n".join(
        [tavily_result["content"] for tavily_result in tavily_results]
    )

    # Wrap the combined web search content into a LangChain Document object
    web_results = Document(page_content=joined_tavily_result)

    # If existing documents are present, append the web results
    if documents is not None:
        documents.append(web_results)
    else:
        # Otherwise, start a new list with the web search results
        documents = [web_results]

    # Return updated state with documents now including web search results and the question
    return {"documents": documents, "question": question}


if __name__ == "__main__":
    # Test the web_search function with a sample question and empty documents list
    web_search(state={"question": "agent memory", "documents": None})
