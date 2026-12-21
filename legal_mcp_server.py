from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import os

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# 1. Base Directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VECTOR_PATH = os.path.join(
    BASE_DIR,
    "vectorstore"
)

# 2. Load Environment Variables

load_dotenv(
    os.path.join(BASE_DIR, ".env")
)

api_key = os.getenv("OPENAI_API_KEY")




# 3. Create MCP Server

mcp = FastMCP(
    "Legal Advisory MCP Server"
)


# 4. Load OpenAI Embeddings

embeddings = OpenAIEmbeddings(
    api_key=api_key,
    model="text-embedding-3-small"
)


# 5. Load FAISS Vector Database

if not os.path.exists(
    os.path.join(VECTOR_PATH, "index.faiss")
):

    raise FileNotFoundError(
        "FAISS database not found. "
        "Run create_vector.py first."
    )


vector_store = FAISS.load_local(
    VECTOR_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print("Legal Vector Database Loaded Successfully!")

print(
    "Total Vectors:",
    vector_store.index.ntotal
)


# 6. Common Legal Search Function

def legal_search(
    question: str,
    category: str
) -> str:

    print("\nQuestion:", question)

    print("Searching Category:", category)

    if not question.strip():

        return "Please enter a legal question."

    if category not in [
        "property",
        "crime",
        "accident"
    ]:

        return "Invalid legal category."

    try:

        # Search with Category Filter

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
            len(docs)
        )

        if not docs:

            return (
                f"No relevant information found "
                f"in {category} PDF documents."
            )

        # Prepare PDF Content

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

        print("Search Error:", str(e))

        return f"Legal Search Error: {str(e)}"


# 7. Property Law Tool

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


# 8. Crime Law Tool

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


# 9. Accident Law Tool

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


# 10. Run MCP Server

if __name__ == "__main__":

    print("Legal Advisory MCP Server Started!")

    mcp.run()