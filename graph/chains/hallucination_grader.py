from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Initialize the OpenAI Chat model with temperature set to 0 for deterministic outputs.
llm = ChatOpenAI(temperature=0)

class GradeHallucinations(BaseModel):
    """
    Structured output model representing whether the generation is grounded in facts.

    """
    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )

# Wrap the LLM to produce structured output adhering to the GradeHallucinations schema.
structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# System prompt to instruct the LLM to assess if an answer is supported by retrieved facts.
system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""

# Build a chat prompt template that contains the system instructions and user input placeholders.
hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

# Compose the prompt template and the structured grader into a runnable sequence for grading hallucinations.
hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader
