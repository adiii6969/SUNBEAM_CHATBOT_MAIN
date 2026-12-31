#Retrive relevant chunks
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb 
from shared.retrieval import retrieve_documents

#Step 1 : 
#Project path
BASE_DIR= Path(__file__).resolve().parent.parent
DB_PATH=BASE_DIR/"knowledge_base1"

load_dotenv()

#Initalize to ChromaDB
db=chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Step 2: 
#Access the existing Collection

collection= db.get_collection(name="Sunbeam_Internship")

#Initalizing same embedding model

emb_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device":"cpu"}
)
print("Retriever initialized successfully!")

#Step 3: Create the retrieval function
def retrieve_documents(question, k=3):
    #convert user question into embeddings
    query_embedding=emb_model.embed_query(question)

    #Search similar chunks in ChromaDB 
    result=collection.query(
        query_embeddings=query_embedding,
        n_results=min(k,collection.count()),
        include=["documents","metadatas","distances"]
    )
    return result

if __name__ == "__main__":

    question = input("\nAsk your question: ")

    results = retrieve_documents(question)

    print("\n========== RETRIEVED DOCUMENTS ==========")

    for i, doc in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]

        print(f"\nDocument {i + 1}")
        print("Internship:", metadata["internship"])
        print("File:", metadata["file_name"])
        print("Distance:", results["distances"][0][i])
        print("Content:", doc)

