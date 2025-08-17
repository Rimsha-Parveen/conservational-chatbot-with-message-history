# zaroori libraries import kr rahe hain
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler
import os
from dotenv import load_dotenv
import uuid
import pickle

# .env file say environment variables load kr rahy hain (agr use ho to)
load_dotenv()

# app ka title show kr rahe hain
st.title('GenAI Search Assistant with Real-Time Web Tools')

# sidebar may user say API key le rahe hain
st.sidebar.header("🛠️ Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")

# Sidebar Chat History Section
st.sidebar.markdown("---")
st.sidebar.subheader("📜 Chat History")

# Har session ka unique ID generate krna
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Chat history file ka naam
history_file = f"chat_{st.session_state.session_id}.pkl"

# Function: purani chat load krne ke liye
def load_chat():
    if os.path.exists(history_file):
        with open(history_file, "rb") as f:
            return pickle.load(f)
    return [{"role": "assistant", "content": "Hi, I'm your GenAI Search Assistant. Ask me anything related to web, research, or general knowledge!"}]

# chat history ko file may save krne ke liye
def save_chat(messages):
    with open(history_file, "wb") as f:
        pickle.dump(messages, f)

# Messages ko load krna
st.session_state.messages = load_chat()

# Sidebar: sirf short question show krna, full chat view pe click se
for idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        if st.sidebar.button(msg["content"][:40] + "...", key=f"msg_{idx}"):
            st.session_state.view_index = idx

# Poora chat display krwana
for idx, msg in enumerate(st.session_state.messages):
    if "view_index" not in st.session_state or idx >= st.session_state.view_index:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# User se naya prompt lena
prompt = st.chat_input("Type your question here...")

if prompt:
    # User ka message session may add krna
    st.session_state.messages.append({"role": "user", "content": prompt})

    # User ka message chat window may show krwana
    with st.chat_message("user"):
        st.write(prompt)

    try:
        # Groq ka LLM initialize krna with API key
        llm = ChatGroq(groq_api_key=api_key, model_name="Llama3-8b-8192")

        # Arxiv sy data lainay k liye wrapper bana rahy hain jisme top 1 result aur 300 characters ki detail ho
        arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=300))

        # Wikipedia sy data lainay k liye wrapper bana rahy hain jisme top 1 result aur 300 characters ki detail ho
        wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300))

        # DuckDuckGo sy general cheezon ki search k liye tool bana rahy hain
        search = DuckDuckGoSearchRun(name="DuckDuckGo Search")

        # Agent create kr rahe hain jo tools ka use kr ke answer dy
        tools = [search, arxiv, wiki]

        agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=True
        )

        # Assistant ka response show krwana
        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = agent.run(prompt, callbacks=[st_cb])
            st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

        # Updated chat ko save krna
        save_chat(st.session_state.messages)

    except Exception as e:
        with st.chat_message("assistant"):
            st.error("Error occurred: " + str(e))

# Agar page refresh ho to session reset krwana
if st.sidebar.button("🧹 New Chat Session"):
    os.remove(history_file) if os.path.exists(history_file) else None
    st.session_state.clear()
    st.experimental_rerun()
