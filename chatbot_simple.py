from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage

load_dotenv()

llm = init_chat_model(
    "qwen2.5:3b", 
    model_provider="ollama"
)

### Testing of Model Invocation ###########
# response = llm.invoke([HumanMessage(content="What is the capital of France?")])
# print(response.content)

class State(TypedDict):
    """State for the graph."""
    messages: Annotated[list, add_messages]
    
    
graph_builder = StateGraph(State)

def chatbot(state: State) -> State:
    # Get the conversation history
    messages = state["messages"]
    # Get the model's response
    response = llm.invoke(messages)
    # Append the response to the conversation
    return {"messages": messages + [response]}
    
graph_builder.add_node("chatbot",chatbot)
graph_builder.add_edge(START,"chatbot",)
graph_builder.add_edge("chatbot",END)
graph = graph_builder.compile()

user_input = input("Enter your question: ")
initial_state = {"messages": [HumanMessage(content=user_input)]}
state = graph.invoke(initial_state)
print("Response:", state["messages"][-1].content)
