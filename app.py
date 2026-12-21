
import asyncio
import os
import json
import sys
import traceback
from pathlib import Path

import streamlit as st

from dotenv import load_dotenv
from openai import OpenAI

from mcp import ClientSession
from mcp.client.stdio import (
    stdio_client,
    StdioServerParameters
)


# =====================================
# 1. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="Legal Advisory AI",
    page_icon="⚖️",
    layout="centered"
)


# =====================================
# 2. Environment Setup
# =====================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = st.secrets.get(
    "OPENAI_API_KEY",
    os.getenv("OPENAI_API_KEY")
)

if not api_key:
    st.error("OPENAI_API_KEY not found in Streamlit Secrets")
    st.stop()

os.environ["OPENAI_API_KEY"] = api_key

client = OpenAI(api_key=api_key)


# =====================================
# 3. Application UI
# =====================================

st.title("⚖️ Legal Advisory AI Chatbot")

st.write(
    "Ask questions related to Property, Crime and Accident."
)

st.caption("Powered by OpenAI + MCP + RAG + FAISS")

st.divider()


# =====================================
# 4. Session State
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================
# 5. Sidebar
# =====================================

st.sidebar.title("Legal Advisory Settings")

st.sidebar.info(
    "AI Model: OpenAI GPT-4.1-mini"
)

st.sidebar.write("Technologies:")

st.sidebar.write("- OpenAI")
st.sidebar.write("- MCP")
st.sidebar.write("- RAG")
st.sidebar.write("- FAISS")

if st.sidebar.button("Clear Chat History"):

    st.session_state.messages = []

    st.rerun()


# =====================================
# 6. System Prompt
# =====================================

SYSTEM_PROMPT = """
You are an Indian Legal Advisory AI Assistant.

You answer questions ONLY about:

1. Property Law
2. Criminal Law
3. Accident Law

IMPORTANT RULES:

1. First, check the relevant retrieved PDF content
   before generating an answer.

2. If relevant information is available in the
   retrieved PDFs, answer using that content.

3. If the retrieved PDFs do not contain sufficient
   information, you may use your general legal
   knowledge about Indian Law.

4. When using general knowledge, clearly mention:

   Source: General Legal Knowledge
   (Not from uploaded PDF documents).

5. Never mix PDF-based information with
   general knowledge without identifying the source.

6. For Property Law, prioritize:
   Land ownership, sale deeds, registration,
   mutation, inheritance, mortgage, tenancy,
   partition and land records.

7. Do not confuse Intellectual Property Law
   with Land and Property Law.

8. For Criminal Law, prioritize:
   Criminal offences, FIR, police complaints,
   bail, arrest, evidence, investigation,
   criminal procedure and punishments.

9. For Accident Law, prioritize:
   Road accidents, motor accident claims,
   compensation, insurance claims, negligence,
   hit-and-run cases and legal procedures.

10. Answer ONLY questions related to Property Law,
    Criminal Law and Accident Law in India.

11. If a question is unrelated to these three
    legal categories, politely refuse and say:

    I can only answer questions related to
    Property Law, Criminal Law and Accident Law
    in India.

12. Never invent legal provisions, sections,
    judgments or case laws.

13. If uncertain about a legal provision,
    clearly mention that it needs verification.

14. Explain legal concepts in simple language.

15. Answer in Bengali if the user asks in Bengali.
    Otherwise, answer in English.

16. Mention that answers are educational
    information, not professional legal advice.
"""


# =====================================
# 7. MCP Agent Function
# =====================================

async def run_agent(question, chat_history):

    server_file = BASE_DIR / "legal_mcp_server.py"

    if not server_file.exists():
        raise FileNotFoundError(
            f"MCP Server file not found: {server_file}"
        )

    # MCP Server Configuration

    server_params = StdioServerParameters(

        command=sys.executable,

        args=[str(server_file)],

        env=os.environ.copy(),

        cwd=str(BASE_DIR)

    )

    # Connect MCP Server

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # Initialize MCP

            await session.initialize()

            # Get MCP Tools

            tools = await session.list_tools()

            openai_tools = []

            for tool in tools.tools:

                openai_tools.append({

                    "type": "function",

                    "function": {

                        "name": tool.name,

                        "description": tool.description or "",

                        "parameters": tool.inputSchema

                    }

                })

            if not openai_tools:

                return "No MCP tools found."

            # =====================================
            # Prepare Messages
            # =====================================

            messages = [

                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                }

            ]

            messages.extend(chat_history)

            messages.append({

                "role": "user",

                "content": question

            })

            # =====================================
            # OpenAI Agent Loop
            # =====================================

            max_iterations = 5

            for attempt in range(max_iterations):

                response = client.chat.completions.create(

                    model="gpt-4.1-mini",

                    messages=messages,

                    tools=openai_tools,

                    tool_choice=(
                        "required" if attempt == 0 else "auto"
                    ),

                    temperature=0

                )

                msg = response.choices[0].message

                # =====================================
                # MCP Tool Calling
                # =====================================

                if msg.tool_calls:

                    messages.append(
                        msg.model_dump(exclude_none=True)
                    )

                    for tool_call in msg.tool_calls:

                        tool_name = tool_call.function.name

                        tool_args = json.loads(
                            tool_call.function.arguments
                        )

                        st.info(
                            f"AI using MCP Tool: {tool_name}"
                        )

                        # Call MCP Tool

                        result = await session.call_tool(

                            tool_name,

                            arguments=tool_args

                        )

                        rag_content = "\n".join(

                            item.text

                            for item in result.content

                            if hasattr(item, "text")

                        )

                        # =====================================
                        # Tool Error Handling
                        # =====================================

                        if result.isError:

                            rag_content = (
                                "MCP Tool Error: " + rag_content
                            )

                        # =====================================
                        # Display Retrieved PDF Content
                        # =====================================

                        with st.expander(
                            f"View Retrieved PDF Content: {tool_name}"
                        ):

                            st.write(rag_content)

                        # =====================================
                        # Add Tool Result
                        # =====================================

                        messages.append({

                            "role": "tool",

                            "tool_call_id": tool_call.id,

                            "content": rag_content

                        })

                    continue

                # =====================================
                # Final Response
                # =====================================

                return (

                    msg.content

                    or "No response generated."

                )

            return (
                "Maximum tool calling limit reached. "
                "Please ask a more specific question."
            )


# =====================================
# 8. Display Chat History
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# 9. Chat Input
# =====================================

question = st.chat_input(
    "Ask Your Legal Question Here..."
)


# =====================================
# 10. Process User Question
# =====================================

if question:

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Legal AI is Thinking..."):

            try:

                chat_history = (
                    st.session_state.messages[:-1]
                )

                answer = asyncio.run(

                    run_agent(

                        question,

                        chat_history

                    )

                )

                st.markdown(answer)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer

                })

            except Exception:

                st.error("Legal AI Application Error")

                st.code(
                    traceback.format_exc()
                )
