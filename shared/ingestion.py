#Load, chunk,embed and store
from pathlib import Path
import os


from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import init_embeddings
from langchain_huggingface import HuggingFaceEmbeddings

import chromadb
load_dotenv()
BASE_DIR=Path(__file__).resolve().parent.parent
DB_PATH=BASE_DIR/"knowledge_base1"
DATA_DIR=BASE_DIR/ "data"
db=chromadb.PersistentClient(path=str(DB_PATH))

all_docs=[]
for file_path in DATA_DIR.rglob("*.txt"):
    loader=TextLoader(str(file_path),encoding="utf-8")
    docs=loader.load()

    for doc in docs:
        doc.metadata["internship"]=file_path.parent.name
        doc.metadata["file_name"]=file_path.name
    all_docs.extend(docs)
    print("Loaded: ",file_path.name)

print("\n Total documents loaded: ",len(all_docs))

# Step 3: Document Chunking
splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)
chunks=splitter.split_documents(all_docs)
print("\nTotal Chunks genrated: ",len(chunks))

for i,chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i+1}")
    print("Internship: ",chunk.metadata["internship"])
    print("Source: ",chunk.metadata["file_name"])
    print("Content: ",chunk.page_content[:200])
    print("Length: ",len(chunk.page_content))

# Step 4: Initialize embedding model 
emb_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
print("Embedding model initialized successfully")

# Step 5:Genrate embeddings
chunk_texts=[
    chunk.page_content for chunk in chunks
]
emb_vectors=emb_model.embed_documents(chunk_texts)
print("\nEmbedding generation completed!")

print("Total chunks:", len(chunk_texts))
print("Total vectors:", len(emb_vectors))
print("Vector dimensions:", len(emb_vectors[0]))

# Step 6 store embeddings in chromadb
collection=db.get_or_create_collection(
    name="Sunbeam_Internship"
)
chunk_ids=[f"chunk_{i}"for i in range(len(chunks))]
chunk_metadata=[chunk.metadata for chunk in chunks]

collection.upsert(
    ids=chunk_ids,
    embeddings=emb_vectors,
    metadatas=chunk_metadata,
    documents=chunk_texts
)
print("\nData stored Successfully!")
print("Total records: ",collection.count())