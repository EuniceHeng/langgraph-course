from typing import Any, Dict
from graph.chains.generation import generation_chain
from graph.state import GraphState

def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE---")

    # Extract question and pre-retrieved documents from the current workflow state
    question = state["question"]
    documents = state["documents"]

    # Invoke the generation chain to produce an answer using the documents as context and the question
    generation = generation_chain.invoke({"context": documents, "question": question})

    # Return updated state containing original documents, question, and generated answer
    return {"documents": documents, "question": question, "generation": generation}
