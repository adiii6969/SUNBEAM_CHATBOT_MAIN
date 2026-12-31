from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

BASE_DIR=Path(__file__).resolve().parent.parent
DB_PATH=BASE_DIR/"knowledge_base1"

#Initialize Chromadb

db=chromadb.PersistentClient(
    path=str(DB_PATH)
)

#Access existing collection
collection=db.get_collection(
    name="Sunbeam_Internship"
)

#initalize embedding model
emb_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
print("Shared retriever initialized successfully!")

def retrieve_documents(question: str, k:int=3):
    """Retrieve relevant documents from ChromaDB."""
    if collection.count()==0:
        return{
            "documents":[[]],
            "metadatas":[[]],
            "distance":[[]]
        }
    #Convert question into embeddings
    query_embedding=emb_model.embed_query(question)

    #Search similar chunks
    results=collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k,collection.count()),
        include=["documents","metadatas","distances"]

    )

    return results