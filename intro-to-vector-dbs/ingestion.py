import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
load_dotenv()
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import CharacterTextSplitter
if __name__ == "__main__":
    print("Ingesting...")
    loader=TextLoader("/Users/pranavkumarsubha/Desktop/intro-to-vector-dbs/mediumblog1.txt")
    documents=loader.load()
    #print(documents)

    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks")
    
    embeddings=OpenAIEmbeddings(openai_api_type=os.environ.get("OPENAI_API_KEY"))

    print("ingesting..")
    PineconeVectorStore.from_documents(texts, embeddings,index_name=os.environ.get("INDEX_NAME"))
    print(f"finished ingesting into Pinecone")