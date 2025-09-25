from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Define a Pydantic data model to structure the routing decision output
class RouteQuery(BaseModel):
    """
    Route a user query to the most relevant datasource.

    """
    # The field specifies choice of data source for the question, either vectorstore or websearch
    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )

# Initialize an OpenAI chat model with zero temperature for predictable routing decisions
llm = ChatOpenAI(temperature=0)

# Wrap the LLM to produce structured output conforming to the RouteQuery schema
structured_llm_router = llm.with_structured_output(RouteQuery)

# System prompt provides instructions to the LLM for routing decision
# It specifies that the vectorstore contains documents on certain specific topics
# The routing should choose vectorstore for questions on those topics, else choose web search
system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""

# Create a chat prompt template including the system instructions and user question placeholder
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

# Compose the prompt and structured output model into a routing chain
# This can be invoked with a question to get a structured routing decision
question_router = route_prompt | structured_llm_router
