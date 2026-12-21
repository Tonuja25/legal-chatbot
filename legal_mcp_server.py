
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os
import sys

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# =====================================
# 1. Vector Database Path
# =====================================



# =====================================
# 2. Load Environment Variables
# =====================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")






mcp = FastMCP(
    "Legal Advisory MCP Server"
)


# =====================================
# 4. Load OpenAI Embeddings
# =====================================

embeddings = OpenAIEmbeddings(
    api_key=api_key,
    model="text-embedding-3-small"
)




vector_store = FAISS.load_local(
    "vectorstore",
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
# 7. Common Legal Search Function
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
            str(e),
            file=sys.stderr
        )

        return (
            f"Legal Search Error: {str(e)}"
        )


# =====================================
# 8. Property Law Tool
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
# 9. Crime Law Tool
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
# 10. Accident Law Tool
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
# 11. Run MCP Server
# =====================================

if __name__ == "__main__":

    print(
        "Legal Advisory MCP Server Started!",
        file=sys.stderr
    )

    mcp.run()
