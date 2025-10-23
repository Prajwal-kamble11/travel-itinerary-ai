# app.py

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List
import operator

import streamlit as st

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from rapidocr_onnxruntime import RapidOCR
from langchain_community.tools import DuckDuckGoSearchRun


# --- 1. Load Environment Variables & Page Config ---
load_dotenv()
st.set_page_config(page_title="Travel Guide AI", page_icon="🗺️")

# --- 2. Initialize Models and Clients (Cached) ---
@st.cache_resource
def get_models():
    """Initializes and returns the LLM and OCR engine."""
    try:
        llm = ChatGroq(temperature=0.2, model_name="meta-llama/llama-4-scout-17b-16e-instruct")
        ocr_engine = RapidOCR()
        return llm, ocr_engine
    except Exception as e:
        st.error(f"Error initializing models: {e}. Please check your API keys.")
        return None, None

llm, ocr_engine = get_models()

# --- 3. Define Tools ---
search_tool = DuckDuckGoSearchRun()

# --- 4. Build the Graph (Cached) ---
@st.cache_resource
def get_agent_graph():
    """Builds and returns the compiled LangGraph agent."""
    tools = [search_tool]
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    class AgentState(TypedDict):
        messages: Annotated[list, operator.add]
        image_path: str
        num_days: int

    def ocr_node(state: AgentState) -> dict:
        result, _ = ocr_engine(state["image_path"])
        text = "\n".join([line[1] for line in result]) if result else "No text found."
        num_days = state["num_days"]
        
        prompt = f"""
        You are an expert travel guide who creates exciting and detailed itineraries. Your goal is to generate a travel plan for a user based on their flight ticket and the duration of their stay.

        1.  First, confirm the key flight details from the document: **origin, destination, and date**.
        2.  Next, use the `duckduckgo_search` tool to find information about the destination city. You must search for: famous places, their timings, must-try local food, unique activities, and interesting fun facts to excite the user.
        3.  Finally, create an exciting, day-by-day itinerary for the user's trip, which is **{num_days} days** long.
        4.  Make the plan sound engaging and personal. Include sections for "Must-Visit Places" and "Must-Try Experiences."

        Here is the document text:
        ---
        {text}
        """
        message = HumanMessage(content=prompt)
        return {"messages": [message]}

    def agent_node(state: AgentState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        if not hasattr(state["messages"][-1], "tool_calls") or not state["messages"][-1].tool_calls:
            return "end"
        return "continue"

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("ocr", ocr_node)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", tool_node)
    graph_builder.set_entry_point("ocr")
    graph_builder.add_edge("ocr", "agent")
    graph_builder.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
    graph_builder.add_edge("tools", "agent")
    return graph_builder.compile()

agent_graph = get_agent_graph()

# --- 5. Streamlit UI ---
st.title("🗺️✈️ AI Travel Guide Generator")
st.markdown("Upload your flight ticket, tell me how long you're staying, and I'll generate an exciting itinerary!")

uploaded_file = st.file_uploader(
    "Choose your ticket image...", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # MODIFIED: Changed use_column_width to use_container_width
    st.image(uploaded_file, caption="Uploaded Ticket", use_container_width=True)
    
    days = st.number_input("How many days will you be staying?", min_value=1, max_value=14, value=3)

    if st.button("Generate Itinerary ✨"):
        file_path = f"temp_{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        initial_state = {"messages": [], "image_path": file_path, "num_days": days}

        with st.spinner("Analyzing your ticket and crafting the perfect trip..."):
            final_state = agent_graph.invoke(initial_state)
            os.remove(file_path)

        st.subheader("Your Personalized Travel Itinerary")
        
        for message in final_state["messages"][1:]:
            if isinstance(message, ToolMessage):
                with st.expander(f"⚙️ I searched the web to get this information..."):
                    st.markdown(message.content)
            elif hasattr(message, "tool_calls") and message.tool_calls:
                pass
            else:
                st.markdown(message.content)