import os
from dotenv import load_dotenv
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")

# 1. Extract and Split Data
extracted_data = load_pdf("data/")
text_chunks = text_split(extracted_data)

# 2. Download Embedding Model
embeddings = download_hugging_face_embeddings()

# 3. Initialize Pinecone
# We set the API key in the environment so the store can find it automatically
os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
index_name = "medicalchat"

# 4. Store in Pinecone 
# Using PineconeVectorStore is the most stable method for your current setup
docsearch = PineconeVectorStore.from_texts(
    [t.page_content for t in text_chunks],
    embeddings,
    index_name=index_name
)

print("Embeddings stored successfully!")