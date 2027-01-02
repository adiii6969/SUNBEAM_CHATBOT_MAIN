#UPDATED IMPLEMENTATION OF tools.py for SINGLE AGENT
from langchain.tools import tool
from RAG_Pipeline.retriever import retrieve_documents
@tool
def retrieve_information(question: str) -> str:
    """
    Search the Sunbeam knowledge base for information about
    internship programs, courses, technologies, curriculum,
    eligibility, duration, fees and training details.
    Use this tool whenever the user asks a question about
    Sunbeam courses or internship programs.
    """
    try:
        results = retrieve_documents(question, k=3)
        if not results["documents"] or not results["documents"][0]:
            return "No relevant information found."
        retrieved_docs = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        response = "INFORMATION RETRIEVED FROM SUNBEAM KNOWLEDGE BASE!!:\n\n"
        for i, doc in enumerate(retrieved_docs):
            metadata = metadatas[i]
            response += f"""
Document {i + 1}
Internship: {metadata.get('internship', 'Unknown')}
File Name: {metadata.get('file_name', 'Unknown')}
Distance: {distances[i]}
Content:
{doc}
----------------------------------------
"""
        return response
    except Exception as e:
        return f"Error while searching Sunbeam information: {str(e)}"
tools = [retrieve_information]
