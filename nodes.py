from dotenv import load_dotenv              # Load environment variables from a .env file
from langgraph.graph import MessagesState   # Import MessagesState, a prebuilt state schema for message handling in LangGraph
from langgraph.prebuilt import ToolNode     # Import ToolNode, a prebuilt node for tool execution in LangGraph

from react import llm, tools  # Import an LLM instance and available tools from a 'react' module

# Load any environment variables needed for API keys or configuration
load_dotenv()

# System message to set the context for the language model
SYSYEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
"""

def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Agent reasoning node function.
    Takes the current state (which contains message history),
    sends the entire message list (with a system prompt prepended) to the LLM for response,
    and returns the updated state with the new message appended.

    """
    response = llm.invoke([{"role": "system", "content": SYSYEM_MESSAGE}, *state["messages"]])
    return {"messages": [response]}

# Create a ToolNode instance with the set of tools for executing actions
tool_node = ToolNode(tools)
