from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
import re

load_dotenv()

llm = init_chat_model(
    "qwen2.5:3b", 
    model_provider="ollama"
)

### Testing of Model Invocation ###########
# response = llm.invoke([HumanMessage(content="What is the capital of France?")])
# print(response.content)

class MessageClassifier(BaseModel):
    message_type: Literal["ui", "api", "performance"] = Field(
        ...,
        description="""
            Classify if the message alligs to a scenario related to UI testing, API testing or performance testing.
            
            For example consider some sample below scenarios : 
            1. **UI Test Scenario**: The example scenario involves a login interaction where users enter credentials and click on a button and interacts other actions on ui elements. This fits the criteria for UI testing.
            2. **API Test Scenario**: The API test scenario involves making HTTP requests to an endpoint, which is typical of API tests.
            3. **Performance Test Scenario**: The performance test scenario involves measuring response times and throughput using some concurent or parallel users.
            """
    )

class State(TypedDict):
    """State for the graph."""
    messages: Annotated[list, add_messages]
    message_type: str | None
    

def classify_message(state: State) -> State:
    """Classify the message as ui or api or performance."""
    if not state["messages"]:
        return state
    
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)
    # Invoke the LLM to classify the last message
    response = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user message as either:
            - 'ui': if it asks a scenario to perform some actions on the web page like Navigation, click, enter etc
            - 'api': if it asks to test an application end point.
            - 'performance': if it ask to analyse the performance of some application or url with some mentioned concurent users
            """
        },
        {
            "role": "user",
            "content": last_message.content
        }
    ])
    return {"message_type": response.message_type}

def router(state: State) -> State:
    message_type = state.get("message_type", "ui")
    if message_type == "ui":
        return {"next": "ui"}
    if message_type == "api":
        return {"next", "api"}
    if message_type == "performance":
        return {"next": "performance"}
    
    return {"next": "ui"} # TODO - will later assign a QA chatbot for default

def ui_test_agent(state: State) -> State:
    last_message = state["messages"][-1]
    messages = [
        {"role": "system",
         "content": """
                    You are given a scenario that describes an interaction between a user and a web application or mobile app. The goal is to identify this as a **UI
                    (User Interface) Test**.
                    

                    **Criteria for Identifying a UI Test:**
                    1. The interaction involves users interacting with visual elements such as buttons, links, text fields, etc.
                    2. The test is focused on verifying the correctness of UI components like form validation, button click responses, and navigation between pages.

                    For example:
                    - **Scenario**: A user navigates to the login page, enters their credentials, clicks on the "Login" button, and successfully logs in.
                    - Identify this as: **UI Test**
                    

                    **Detailed Description for UI Tests:**
                    UI tests typically involve verifying that all visual elements (e.g., buttons, links, forms) are functioning correctly. They often check:
                    - Form validation
                    - Button click responses
                    - Navigation between pages


                    **Example Scenarios:**
                    - A user navigates through multiple screens in a web application.
                    - Users enter data into forms and verify that they are validated correctly.
                    - Button clicks result in the expected page navigation.
                    
                    - Strictly : Only return "ui" and nothing else
                    """
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}

def api_test_agent(state: State) -> State:
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """
            You are given a scenario that describes interactions with APIs (Application Programming Interfaces). The goal is to identify this as an **API Test**.
            

            **Criteria for Identifying an API Test:**
            1. The interaction involves making HTTP requests (GET, POST, PUT, DELETE, etc.) to backend APIs.
            2. The test is focused on verifying API endpoints like request/response validation, error handling, and response data correctness.

            For example:
            - **Scenario**: A user makes a request to the API endpoint `/api/login` with their credentials, and the response includes an authentication token.
            - Identify this as: **API Test**

            **Detailed Description for API Tests:**
            API tests typically involve verifying that HTTP requests are processed correctly. They often check:
            - Endpoint validation
            - Request/response data correctness
            - Error handling responses


            **Example Scenarios:**
            - Users make requests to an API endpoint for user information.
            - Requests include authentication tokens and verify their validity.
            - Responses from APIs are checked for expected data formats.
            
            - Strictly : Only return "api" and nothing else
            """
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}


def performance_test_agent(state: State) -> State:
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """
            You are given a scenario that describes performance-related interactions with applications. The goal is to identify this as a **Performance Test**.

            **Criteria for Identifying a Performance Test:**
            1. The interaction involves measuring the application's response times, throughput, or other performance metrics.
            2. The test is focused on identifying bottlenecks, load balancing, and overall system scalability.

            For example:
            - **Scenario**: A user makes multiple requests to the `/api/users` endpoint, and we measure the time it takes to process these requests.
            - Identify this as: **Performance Test**

            **Detailed Description for Performance Tests:**
            Performance tests typically involve measuring how an application performs under load. They often check:
            - Response times
            - Throughput (number of requests processed per unit of time)
            - Load balancing

            For more examples and specific criteria, refer to the following resources:
            1. [Performance Testing Overview](https://example.com/performance-testing)
            2. [Load Testing Techniques](https://example.com/load-testing)

            **Example Scenarios:**
            - Multiple users simultaneously make API requests.
            - Requests include different types of data (e.g., large files or complex queries).
            - Response times are measured and analyzed to identify bottlenecks.
            
            - Strictly : Only return "performance" and nothing else
            """
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}


def qa_chatbot_agent(state: State) -> State:
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """
            You a Question Answer QA chat bot. U need to answer the question passed by the user.
            """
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
graph_builder.add_node("ui", ui_test_agent)
graph_builder.add_node("api", api_test_agent)
graph_builder.add_node("performance", performance_test_agent)

graph_builder.add_edge(START, "classfier")
graph_builder.add_edge("classfier", "router")
graph_builder.add_conditional_edges("router", lambda state: state.get("next"), {"ui": "ui", "api": "api", "performance": "performance"})
graph_builder.add_edge("ui", END)
graph_builder.add_edge("api", END)
graph_builder.add_edge("performance", END)


graph = graph_builder.compile()


def run_chatbot():
    state = {"messages": [], "message_type": None}
    while True:
        user_input = input("Enter the scenario to test : \n")
        user_input =  result = re.sub(r'[\s\-_]+', '', user_input)
        if user_input.lower().strip() in {"exit", "quit", "q", "bye", "goodbye"}:
            print("Exiting chat.")
            break
        
        state["messages"] = state.get("messages", []) + [{"role": "user", "content": user_input}]
        
        state = graph.invoke(state)
        
        if state.get("messages") and len(state["messages"]) > 0:
            last_mesage = state["messages"][-1]
            print("Chatbot:", last_mesage.content)
            
            
if __name__ == "__main__":
    run_chatbot()
    
    # Navigate to google.com and search langgraph. Can u perform this for 5 concurrent users

    # A user makes multiple requests to the `/api/users` endpoint, and we measure the time it takes to process these requests




