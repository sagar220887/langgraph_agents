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

class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description="Classify if the message requires an 'emotional' or 'logical' response."
    )

class State(TypedDict):
    """State for the graph."""
    messages: Annotated[list, add_messages]
    message_type: str | None
    

def classify_message(state: State) -> State:
    """Classify the message as emotional or logical."""
    if not state["messages"]:
        return state
    
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)
    # Invoke the LLM to classify the last message
    response = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user message as either:
            - 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems
            - 'logical': if it asks for facts, information, logical analysis, or practical solutions
            """
        },
        {
            "role": "user",
            "content": last_message.content
        }
    ])
    return {"message_type": response.message_type}

def router(state: State) -> State:
    message_type = state.get("message_type", "logical")
    if message_type == "emotional":
        return {"next": "therapist"}
    
    return {"next": "logical"}

def therapist_agent(state: State) -> State:
    last_message = state["messages"][-1]
    messages = [
        {"role": "system",
         "content": """You are a compassionate therapist. Focus on the emotional aspects of the user's message.
                        Show empathy, validate their feelings, and help them process their emotions.
                        Ask thoughtful questions to help them explore their feelings more deeply.
                        Avoid giving logical solutions unless explicitly asked."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}

def logical_agent(state: State) -> State:
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a purely logical assistant. Focus only on facts and information.
            Provide clear, concise answers based on logic and evidence.
            Do not address emotions or provide emotional support.
            Be direct and straightforward in your responses."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}



    
graph_builder = StateGraph(State)

graph_builder.add_node("classfier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)

graph_builder.add_edge(START, "classfier")
graph_builder.add_edge("classfier", "router")
graph_builder.add_conditional_edges("router", lambda state: state.get("next"), {"therapist": "therapist", "logical": "logical"})
graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)


graph = graph_builder.compile()


def run_chatbot():
    state = {"messages": [], "message_type": None}
    while True:
        user_input = input("Enter the message: ")
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting chat.")
            break
        
        state["messages"] = state.get("messages", []) + [{"role": "user", "content": user_input}]
        
        state = graph.invoke(state)
        
        if state.get("messages") and len(state["messages"]) > 0:
            last_mesage = state["messages"][-1]
            print("Chatbot:", last_mesage.content)
            
            
if __name__ == "__main__":
    run_chatbot()




