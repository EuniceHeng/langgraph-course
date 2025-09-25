from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever

def retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RETRIEVE---")

    # Extract the question from the current workflow state
    question = state["question"]

    # Use the external retriever module to fetch documents relevant to the question
    documents = retriever.invoke(question)

    # Return updated state including the retrieved documents and the question for next workflow steps
    return {"documents": documents, "question": question}
