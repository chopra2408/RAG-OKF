import os

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store


def _normalize_document_name(document_name: str | None) -> str:
    if not document_name:
        return ""

    normalized = os.path.basename(os.path.normpath(document_name.strip()))
    return normalized.replace("\\", "/")


def retrieve_documents(state: AgentState):
    query = state["messages"][-1].content
    vector_store = get_vector_store()

    search_kwargs = {"k": 10}

    # doc_name = _normalize_document_name(state.get("document_name"))
    # if doc_name:
    #     search_kwargs["filter"] = {
    #         "source": {
    #             "$in": [
    #                 os.path.normpath(f"uploads/{doc_name}"),
    #                 os.path.normpath(f"uploads\\{doc_name}"),
    #                 f"uploads/{doc_name}",
    #                 f"uploads\\{doc_name}",
    #             ]
    #         }
    #     }
    
    doc_name = state.get("document_name")
    if doc_name:
        search_kwargs["filter"] = {
            "document_name": doc_name  # Perfect exact match!
        }
        print(f"Applying filter for document: {doc_name}")

    retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    docs = retriever.invoke(query)

    context_parts = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        doc_type = doc.metadata.get("type", "text")
        method = doc.metadata.get("extraction_method", "standard_text")

        context_parts.append(
            f"[Source: {source} | Page: {page} | Type: {doc_type} | Extracted via: {method}]:\n{doc.page_content}"
        )

    final_context = "\n\n".join(context_parts)
    return {"context": final_context}


def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))

    full_system_prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}

    You are answering a user's question based ONLY on the provided context below.

    RULES:
    1. If the answer is not contained in the context, say "I cannot answer this based on the provided documents." Do not guess.
    2. You MUST cite your sources for every claim you make.
    3. Use the metadata provided in the context blocks to write your citations.

    EXAMPLE FORMAT:
    "The revenue grew by 20% in 2024 (Source: Q3_Report.pdf, Page 14). This was largely driven by software sales (Source: Q3_Report.pdf, Page 15)."

    CONTEXT:
    {state['context']}
    """

    messages = [SystemMessage(content=full_system_prompt)] + state["messages"]
    response = llm.invoke(messages)

    return {"messages": [response]}


v1_workflow = StateGraph(AgentState)
v1_workflow.add_node("retrieve", retrieve_documents)
v1_workflow.add_node("generate", generate_answer)

v1_workflow.set_entry_point("retrieve")
v1_workflow.add_edge("retrieve", "generate")
v1_workflow.add_edge("generate", END)

v1_app = v1_workflow.compile()