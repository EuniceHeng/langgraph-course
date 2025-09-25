from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

# Import custom chains for grading and routing questions
from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import RouteQuery, question_router

# Import constants for different workflow states
from graph.consts import GENERATE, GRADE_DOCUMENTS, RETRIEVE, WEBSEARCH

# Import nodes representing different processing steps
from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.state import GraphState

# Load environment variables from a .env file
load_dotenv()

"""
The code below implements a multi-step question-answering workflow using LangGraph that manages 
information retrieval, answer generation, and quality control through a directed graph with key decision points.

1. Question Routing:
    * The question is analyzed by a router to decide the primary information source:
        * Route to RETRIEVE documents from an internal vectorstore using semantic similarity search.
        * Or route to WEBSEARCH for live external web search.

2. Document Retrieval (Vectorstore):
    * If routed to RETRIEVE, relevant documents are fetched based on similarity to the question.

3. Document Grading:
    * Retrieved documents are evaluated for relevance and quality.

4. Decision to Generate or Perform Web Search:
    * If retrieved documents are sufficiently relevant and of good quality, answer generation proceeds using these documents.
    * If the documents are inadequate or not relevant enough, and if web search data is available or can be included, 
        the system routes to WEBSEARCH to obtain additional or fresher information.
    * Thus, web search is a fallback or supplement triggered only after evaluation shows vectorstore documents are insufficient.

5. Answer Generation:
    * The system generates an answer using the chosen set of documents (from vectorstore or augmented with web search).

6. Answer Grading:
    * The generated answer is graded for two key aspects:
        * Whether it is grounded in source documents without hallucinations.
        * Whether it meaningfully addresses the original question.

    * Depending on the grading results, the workflow may:
        * Accept the answer and end if useful.
        * Retry generation if hallucinations are detected.
        * Trigger web search if the answer is grounded but does not adequately address the question.

7. Web Search (if triggered):
    * When invoked at the decision points above, an external web search is performed to supplement or replace insufficient internal retrievals.
    * Web search results are incorporated into generation attempts.

8. Workflow Completion:
    * The graph loops through generation and grading until a satisfactory answer is produced or the process ends.

"""

def decide_to_generate(state):
    # Decide the next action based on whether web_search results exist and documents are relevant
    print("---ASSESS GRADED DOCUMENTS---")

    if state["web_search"]:
        print(
            "---DECISION: NOT ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, INCLUDE WEB SEARCH---"
        )
        return WEBSEARCH  # Route to web search if web search data present and relevant
    else:
        print("---DECISION: GENERATE---")
        return GENERATE  # Otherwise, proceed to generate an answer

def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    # Evaluate if generated content is faithful to source documents and addresses the question
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    # Grade the generation for hallucinations against source documents
    score = hallucination_grader.invoke(
        {"documents": documents, "generation": generation}
    )

    if hallucination_grade := score.binary_score:
        # If generation is grounded, grade how well it answers the question
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        score = answer_grader.invoke({"question": question, "generation": generation})
        if answer_grade := score.binary_score:
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"  # Generation is relevant and useful
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"  # Generation off-topic or insufficient
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"  # Generation contains hallucinations; retry needed

def route_question(state: GraphState) -> str:
    # Determine initial routing of the question based on source recommendation
    print("---ROUTE QUESTION---")
    question = state["question"]
    source: RouteQuery = question_router.invoke({"question": question})
    if source.datasource == WEBSEARCH:
        print("---ROUTE QUESTION TO WEB SEARCH---")
        return WEBSEARCH
    elif source.datasource == "vectorstore":
        print("---ROUTE QUESTION TO RAG---")
        return RETRIEVE

# Create a workflow state graph to manage the question answering process
workflow = StateGraph(GraphState)

# Add nodes representing different stages in the workflow
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEBSEARCH, web_search)

# Set entry points based on question routing decision
workflow.set_conditional_entry_point(
    route_question,
    {
        WEBSEARCH: WEBSEARCH,
        RETRIEVE: RETRIEVE,
    },
)

# Define edges and conditional transitions between stages
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {
        WEBSEARCH: WEBSEARCH,
        GENERATE: GENERATE,
    },
)

workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {
        "not supported": GENERATE,
        "useful": END,
        "not useful": WEBSEARCH,
    },
)

workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(GENERATE, END)

# Compile the workflow graph into an executable application
app = workflow.compile()

# Generate a PNG visualization of the workflow graph saved as 'graph.png'
app.get_graph().draw_mermaid_png(output_file_path="graph.png")
