from dotenv import load_dotenv
load_dotenv()  # Load environment variables from a .env file into the system environment

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeEmbeddings


# List of URLs to load web documents for processing
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

# Load documents from each URL using WebBaseLoader, returns list of documents per URL
docs = [WebBaseLoader(url).load() for url in urls]

# Flatten the list of lists into a single list of documents
docs_list = [item for sublist in docs for item in sublist]

# Create a text splitter instance to divide text into chunks of 250 characters with no overlap
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)

# Split each loaded document into smaller chunks for processing
doc_splits = text_splitter.split_documents(docs_list)

# Create a vectorstore from documents and save it locally
# vectorstore = Chroma.from_documents(
#     documents=doc_splits,
#     collection_name="rag-chroma",
#     embedding=PineconeEmbeddings(), # Could also use OpenAIEmbeddings
#     persist_directory="./.chroma",  # Directory to persist vectorstore data
# )

# Initialize a retriever object from an existing persisted Chroma vectorstore
retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=PineconeEmbeddings() # OpenAIEmbeddings(),  # Encode queries
).as_retriever()
