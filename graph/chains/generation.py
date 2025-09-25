from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Initialize the OpenAI chat model with zero temperature for deterministic responses
llm = ChatOpenAI(temperature=0)

# Pull a Retrieval-Augmented Generation (RAG) prompt template from the LangChain Hub
prompt = hub.pull("rlm/rag-prompt")

# Create a generation chain by composing the prompt with the chat model and a string output parser
generation_chain = prompt | llm | StrOutputParser()
