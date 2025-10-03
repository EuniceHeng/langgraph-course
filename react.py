# Import necessary libraries
from dotenv import load_dotenv              # For loading environment variables from a .env file
from langchain_core.tools import tool       # For defining custom tools that can be used with LangChain
from langchain_openai import ChatOpenAI     # For connecting to OpenAI's chat models
from langchain_tavily import TavilySearch   # For using Tavily search API as a tool

# Load environment variables from .env file (e.g., API keys)
load_dotenv()

# Define a custom tool using the @tool decorator
@tool
def triple(num: float) -> float:
    """
    A simple custom tool that multiplies a given number by 3.
    param num: a number to triple
    returns: the triple of the input number
    """
    return float(num) * 3  # Convert to float and multiply by 3

# List of tools available for the LLM
tools = [
    TavilySearch(max_results=1),  # Use Tavily search with only 1 maximum result
    triple                        # Include the custom triple tool
]

# Initialize the ChatOpenAI LLM (using gpt-4o-mini model)
# and bind the defined tools so the model can use them during interactions
llm = ChatOpenAI(
    model="gpt-4o-mini",  # Model name
    temperature=0         # Making output deterministic
).bind_tools(tools)
