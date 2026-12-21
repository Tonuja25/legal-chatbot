
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os
import sys

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# =====================================
# 1. Base Directory
# =====================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

VECTOR_PATH = os.path.join(
    BASE_DIR,
    "vectorstore"
)


# =====================================
# 2. Environment Setup
# =====================================

load_dotenv(
    os.path.join(BASE_DIR, ".env")
)

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:

    print(
        "OPENAI_API_KEY not found!",
        file=sys.stderr
    )

    raise ValueError(
        "OPENAI_API_KEY not found"
    )


# =====================================
# 3. MCP Server
# =====================================

mcp = FastMCP(
    "Legal Advisory MCP Server"
)


# =====================================
# 4. OpenAI Embeddings
# =====================================

embeddings = OpenAIEmbeddings(

    api_key=api_key,

    model="text-embedding-3-small"

)


# =====================================
# 5. Load FAISS Vector Database
# =====================================

if not os.path.isdir(VECTOR_PATH):

    raise FileNotFoundError(
        f"Vectorstore folder not found: {VECTOR_PATH}"
    )

vector_store = FAISS.load_local(

    VECTOR_PATH,

    embeddings,

    allow_dangerous_deserialization=True

)

print(
    "Legal Vector Database Loaded Successfully!",
    file=sys.stderr
)

print(
    "Total Vectors:",
    vector_store.index.ntotal,
    file=sys.stderr
)


# =====================================
# 6. Common Legal Search Function
# =====================================

def legal_search(
    question: str,
    category: str
) -> str:

    print(
        "\nQuestion:",
        question,
        file=sys.stderr
    )

    print(
        "Searching Category:",
        category,
        file=sys.stderr
    )

    if not question or not question.strip():

        return "Please enter a legal question."

    if category not in [
        "property",
        "crime",
        "accident"
    ]:

        return "Invalid legal category."

    try:

        # Category Filter Search

        docs = vector_store.similarity_search(

            question,

            k=5,

            filter={
                "category": category
            },

            fetch_k=max(
                20,
                vector_store.index.ntotal
            )

        )

        print(
            "Filtered Documents Found:",
            len(docs),
            file=sys.stderr
        )

        if not docs:

            return (
                f"No relevant information found "
                f"in {category} PDF documents."
            )

        # Prepare Retrieved PDF Content

        results = []

        for index, doc in enumerate(docs):

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            content = doc.page_content

            results.append(
                f"""
Document Result: {index + 1}

Source PDF: {source}

Category: {category}

PDF Content:
{content}
"""
            )

        return "\n\n".join(results)

    except Exception as e:

        print(
            "Search Error:",
            repr(e),
            file=sys.stderr
        )

        return (
            f"Legal Search Error: {str(e)}"
        )


# =====================================
# 7. Property Law Tool
# =====================================

@mcp.tool()
def search_property_law(question: str) -> str:

    """
    Search property-related legal PDF documents.

    Topics:
    - Land ownership
    - Property registration
    - Land mutation
    - Inheritance
    - Property disputes
    - Sale deed
    - Property documents
    """

    return legal_search(
        question,
        "property"
    )


# =====================================
# 8. Crime Law Tool
# =====================================

@mcp.tool()
def search_crime_law(question: str) -> str:

    """
    Search crime-related legal PDF documents.

    Topics:
    - FIR
    - Theft
    - Fraud
    - Cybercrime
    - Criminal laws
    - Police complaints
    - Criminal procedures
    """

    return legal_search(
        question,
        "crime"
    )


# =====================================
# 9. Accident Law Tool
# =====================================

@mcp.tool()
def search_accident_law(question: str) -> str:

    """
    Search accident-related legal PDF documents.

    Topics:
    - Road accidents
    - Motor insurance
    - Accident claims
    - Compensation
    - Third-party insurance
    - Accident procedures
    """

    return legal_search(
        question,
        "accident"
    )


# =====================================
# 10. Run MCP Server
# =====================================

if __name__ == "__main__":

    print(
        "Legal Advisory MCP Server Started!",
        file=sys.stderr
    )

    mcp.run()
