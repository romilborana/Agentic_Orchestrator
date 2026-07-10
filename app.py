import streamlit as st
import sys
import os

# Add the parent directory to sys.path so we can import the graph from run_demo
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from run_demo import graph, AgentState

st.set_page_config(page_title="Agentic Orchestrator", page_icon="🤖", layout="wide")

st.title("🤖 Agentic AI Orchestrator")
st.markdown("A multi-agent FSM system built with **LangGraph** and **Groq**.")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history on load
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Enter a task (e.g., 'Who is the founder of python?')"):
    
    # Display user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        final_answer = ""
        
        # We will use st.status to show the agent's "thinking" steps (the FSM nodes)
        with st.status("Agent is thinking...", expanded=True) as status:
            
            # Prepare the state for LangGraph
            initial_state = AgentState(
                input_task=prompt,
                plan=[],
                completed_steps=[],
                messages=[],
                retry_count=0,
                final_answer=""
            )

            # Stream the graph execution!
            for event in graph.stream(initial_state):
                
                if 'planner_node' in event:
                    st.write("🧠 **Planner Node:** Created plan:")
                    for task in event['planner_node']['plan']:
                        st.write(f"- {task}")
                
                if 'executor_node' in event:
                    # Show the step that was just completed
                    completed = event['executor_node']['completed_steps'][0]
                    st.write(f"⚙️ **Executor Node:** Finished -> *{completed}*")
                
                if 'final_writer_node' in event:
                    st.write("✍️ **Final Writer:** Synthesizing results...")
                    final_answer = event['final_writer_node']['final_answer']
            
            status.update(label="Task Complete!", state="complete", expanded=False)
            
        # Display the final synthesized answer
        if final_answer:
            st.markdown(final_answer)
            st.session_state.messages.append({"role": "assistant", "content": final_answer})
        else:
            st.error("Agent failed to produce a final answer.")
