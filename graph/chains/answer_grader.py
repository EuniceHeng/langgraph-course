from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class GradeAnswer(BaseModel):
    # Defines the structured output model that expects a binary boolean score
    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


# Initialize a chat-based OpenAI language model with zero temperature for deterministic output
llm = ChatOpenAI(temperature=0)

# Wrap the LLM to produce structured output conforming to the GradeAnswer schema
structured_llm_grader = llm.with_structured_output(GradeAnswer)

# System message defining grading behavior for the LLM: give binary 'yes' or 'no' if answer resolves question
system = """You are a grader assessing whether an answer addresses / resolves a question \n 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""

# Create a chat prompt template with system and human messages including placeholders for
# actual question and generation
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

# Define a runnable sequence: first format prompt, then pass to structured LLM grader for graded output
answer_grader: RunnableSequence = answer_prompt | structured_llm_grader
