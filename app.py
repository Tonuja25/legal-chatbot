
import asyncio
import os
import json
import sys
import streamlit as st

from dotenv import load_dotenv
from openai import OpenAI

from mcp import ClientSession
from mcp.client.stdio import (
    stdio_client,
    StdioServerParameters
)


# =====================================
# 1. Environment Setup
# =====================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in .env file")
    st.stop()

client = OpenAI(api_key=api_key)


# =====================================
# 2. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="Legal Advisory AI",
    page_icon="⚖️",
    layout="centered"
)

st.title("⚖️ Legal Advisory AI Chatbot")

st.write(
    "Ask questions related to Property, Crime and Accident."
)

st.caption("Powered by OpenAI + MCP + RAG + FAISS")

st.divider()


# =====================================
# 3. Session State
# =====================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# =====================================
# 4. Sidebar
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
# 5. Display Chat History
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# 6. MCP Agent Function
# =====================================

async def run_agent(question, chat_history):

    # MCP Server Configuration

    server_params = StdioServerParameters(

        command=sys.executable,

        args=["legal_mcp_server.py"],

        env=os.environ.copy()

    )

    # Connect MCP Server

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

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
            # System Prompt
            # =====================================

            system_prompt = """
You are an Indian Legal Advisory AI Assistant.

You answer questions using uploaded PDF documents
through MCP tools connected to a FAISS vector database.

AVAILABLE MCP TOOLS:

1. search_property_law
2. search_crime_law
3. search_accident_law

IMPORTANT INSTRUCTIONS:

1. Always search uploaded PDF documents before answering.

2. For property-related questions, call search_property_law.

3. For crime-related questions, call search_crime_law.

4. For accident-related questions, call search_accident_law.

5. Search the appropriate PDF collection for definitions,
   legal concepts and educational questions too.

6. Use the retrieved PDF content as the primary source.

7. Read the complete retrieved information carefully.

8. If relevant information is found, explain it clearly.

9. Never ignore relevant information returned by MCP tools.

10. If no relevant information is found, say:
"The uploaded documents do not contain sufficient information."

11. Do not invent legal sections, acts or provisions.

12. Mention the PDF source whenever available.

13. Do not claim to be a lawyer.

14. Use simple language.

15. If the user asks in Bengali, answer in Bengali.

16. Distinguish general legal information from professional
    legal advice.

17. For case-specific legal advice, recommend consulting
    a qualified lawyer.

18. Do not provide generic answers as if they came from
    uploaded PDFs.

19. Do not say information is missing if relevant information
    is available in MCP results.

20. If a tool returns an error, explain the error rather than
    pretending that the search succeeded.
    21. Select only ONE relevant MCP tool for each question.

22. Never call all three MCP tools for a general question.

23. If the question is about property law,
    call search_property_law.

24. If the question is about crime law,
    call search_crime_law.

25. If the question is about accident law,
    call search_accident_law.

26. If the question is unrelated to the three legal categories,
    explain that the chatbot supports only Property, Crime
    and Accident law.

"""

            # =====================================
            # Prepare Messages
            # =====================================

            messages = [

                {
                    "role": "system",
                    "content": system_prompt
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

                    tool_choice="required" if attempt == 0 else "auto",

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
                        # Display Retrieved Content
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
# 7. Chat Input
# =====================================

question = st.chat_input(
    "Ask Your Legal Question Here..."
)


# =====================================
# 8. Process User Question
# =====================================

if question:

    # Save User Question

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    # Display User Question

    with st.chat_message("user"):

        st.markdown(question)

    # Assistant Response

    with st.chat_message("assistant"):

        with st.spinner("Legal AI is Thinking..."):

            try:

                # Previous Chat History

                chat_history = (
                    st.session_state.messages[:-1]
                )

                # Run MCP Agent

                answer = asyncio.run(

                    run_agent(

                        question,

                        chat_history

                    )

                )

                # Display Answer

                st.markdown(answer)

                # Save Assistant Response

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer

                })

            except Exception as e:

                st.error(
                    f"Error: {repr(e)}"
                )
