from typing import Any, Dict
from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState

def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Assess relevance of each retrieved document to the question.
    If any document is irrelevant, sets a flag to trigger a web search fallback.

    Args:
        state (GraphState): Current graph state containing question and documents.

    Returns:
        dict: Updated state with filtered relevant documents and flag for web search.

    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False  # Flag indicates if web search will be needed due to irrelevant docs

    for d in documents:
        # Use retrieval grader chain to check relevance of each document's content to the question
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score
        if grade.lower() == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)  # Keep relevant documents
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = True  # Mark web_search flag to true if any doc is irrelevant
            continue

    # Return updated state with only relevant docs and web_search flag for downstream decisions
    return {"documents": filtered_docs, "question": question, "web_search": web_search}
