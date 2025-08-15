import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
load_dotenv()
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

if __name__ == "__main__":
    print("Retrieving...")
    embeddings=OpenAIEmbeddings()
    llm=ChatOpenAI()
    query ="what is Pinecone in machine learning?"
    chain = PromptTemplate.from_template(template=query) | llm
    result=chain.invoke(input={})
    print(result.content)

    vectorstore = PineconeVectorStore(
        index_name=os.environ.get("INDEX_NAME"),
        embedding=embeddings)
    retriever_qa_chat_prompt=hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain=create_stuff_documents_chain(llm, retriever_qa_chat_prompt)
    retrieval_chain=create_retrieval_chain(
        retriever=vectorstore.as_retriever(),
        combine_docs_chain=combine_docs_chain)
    result = retrieval_chain.invoke(input={"input": query})
    print(result)
    print("Finished retrieving from Pinecone")