from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm

def call_llm(state: AgentState):
    llm = get_llm() # You can pass provider dynamically here
    
    # Prepend the custom system prompt
    messages = [SystemMessage(content=state["system_prompt"])] + state["messages"]
    
    response = llm.invoke(messages)
    return {"messages": [response]}

# Build Graph
v0_workflow = StateGraph(AgentState)
v0_workflow.add_node("llm", call_llm)
v0_workflow.set_entry_point("llm")
v0_workflow.add_edge("llm", END)

v0_app = v0_workflow.compile()