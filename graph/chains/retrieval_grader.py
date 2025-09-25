from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Instantiate the LLM chat model with temperature zero for deterministic output
llm = ChatOpenAI(temperature=0)

class GradeDocuments(BaseModel):
    """Defines the output schema for grading documents' relevance.

    The output is a binary string field:
    - 'yes' indicates the document is relevant to the question.
    - 'no' indicates the document is not relevant.

    """
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

# Wrap the LLM to produce output structured according to GradeDocuments schema
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# System message instructing the LLM to grade document relevance to a user question
system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

# Create a chat prompt template combining system instructions and user inputs
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

# Define a runnable grader sequence chaining prompt formatting and structured grading LLM
retrieval_grader = grade_prompt | structured_llm_grader
