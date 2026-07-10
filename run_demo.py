import operator
from typing import TypedDict, Annotated, List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv
import sys

# Try to load from .env
load_dotenv()

# Check for API Key
if not os.environ.get("GROQ_API_KEY"):
    print("❌ ERROR: GROQ_API_KEY environment variable is not set.")
    print("Please create a .env file in this directory with GROQ_API_KEY=your_key")
    sys.exit(1)

# --- 1. STATE & SCHEMAS ---
class AgentState(TypedDict):
    input_task: str
    plan: List[str]
    completed_steps: Annotated[List[str], operator.add]
    messages: Annotated[List[BaseMessage], operator.add]
    retry_count: int
    final_answer: str

class PlanSchema(BaseModel):
    tasks: List[str] = Field(description="Step by step tasks to solve the user's request. Must be actionable via tools.")

# --- 2. TOOLS ---
@tool
def search_tool(query: str) -> str:
    """Simulates searching the web for facts."""
    print(f"    [TOOL] Searching for: {query}")
    if "founder of python" in query.lower():
        return "Guido van Rossum"
    return "No results found."

tools = [search_tool]
# Use Llama 3.3 70B via Groq
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
llm_with_tools = llm.bind_tools(tools)

# --- 3. NODES ---
def planner_node(state: AgentState):
    print("\n[NODE] Planner: Analyzing request and generating tasks...")
    planner_llm = llm.with_structured_output(PlanSchema)
    sys_msg = SystemMessage(content="You are an expert planner. Break the user's request into small, tool-executable steps. NEVER answer directly.")
    response = planner_llm.invoke([sys_msg, HumanMessage(content=state['input_task'])])
    
    print(f"       -> Plan generated: {response.tasks}")
    return {"plan": response.tasks, "messages": [AIMessage(content=f"Created plan: {response.tasks}")]}

def executor_node(state: AgentState):
    current_plan = list(state.get('plan', []))
    if not current_plan:
        return {}
        
    next_task = current_plan[0]
    print(f"\n[NODE] Executor: Working on -> '{next_task}'")
    
    sys_msg = SystemMessage(content="You are an executor. Use the provided tools to complete the task. Return the tool call. Only return valid JSON tool calls.")
    
    tool_outputs = []
    try:
        response = llm_with_tools.invoke([sys_msg, HumanMessage(content=next_task)])
        
        if response.tool_calls:
            for tcall in response.tool_calls:
                if tcall['name'] == 'search_tool':
                    result = search_tool.invoke(tcall['args'])
                    tool_outputs.append(f"Tool {tcall['name']} returned: {result}")
        else:
            tool_outputs.append("LLM did not call a tool, assumed task completion.")
    except Exception as e:
        # Groq occasionally formats tool calls as XML instead of JSON, causing a 400 error.
        # We catch it here so the agent doesn't crash, but instead sees the error and recovers!
        print(f"    [WARNING] LLM API Error: {e}")
        tool_outputs.append(f"LLM API Tool Calling Error: {e}. Please try a different approach or skip tool usage.")
        
    current_plan.pop(0)
    
    return {
        "plan": current_plan, 
        "completed_steps": [next_task], 
        "messages": [AIMessage(content=str(tool_outputs))]
    }

def final_writer_node(state: AgentState):
    print("\n[NODE] Final Writer: Synthesizing results...")
    sys_msg = SystemMessage(content="Synthesize the conversation history into a clear, concise final answer for the user.")
    response = llm.invoke([sys_msg] + state['messages'] + [HumanMessage(content=state['input_task'])])
    
    return {"final_answer": response.content}

# --- 4. ROUTING & COMPILATION ---
def router(state: AgentState) -> str:
    if len(state.get('plan', [])) > 0:
        return "executor_node"
    return "final_writer_node"

builder = StateGraph(AgentState)
builder.add_node("planner_node", planner_node)
builder.add_node("executor_node", executor_node)
builder.add_node("final_writer_node", final_writer_node)

builder.add_edge(START, "planner_node")
builder.add_edge("planner_node", "executor_node")
builder.add_conditional_edges("executor_node", router)
builder.add_edge("final_writer_node", END)

graph = builder.compile()

# --- 5. EXECUTION ---
if __name__ == "__main__":
    task_input = "Who is the founder of python?"
    print("="*50)
    print(f"🧑 User Task: {task_input}")
    print("="*50)
    
    initial_state = AgentState(
        input_task=task_input,
        plan=[],
        completed_steps=[],
        messages=[],
        retry_count=0,
        final_answer=""
    )

    for output in graph.stream(initial_state):
        pass # print statements in nodes handle output

    print("\n========== FINAL OUTPUT ==========")
    if 'final_writer_node' in output:
        print(output['final_writer_node']['final_answer'])
