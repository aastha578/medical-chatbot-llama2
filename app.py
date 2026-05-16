import os
from flask import Flask, render_template, request
from dotenv import load_dotenv
from src.helper import download_hugging_face_embeddings
from src.prompt import *
from langchain_pinecone import PineconeVectorStore
from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

app = Flask(__name__)
load_dotenv()

# Setup Environment
os.environ['PINECONE_API_KEY'] = os.environ.get("PINECONE_API_KEY")

# 1. Load Embeddings & Vector Store
embeddings = download_hugging_face_embeddings()
index_name = "medicalchat"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

# 2. Setup LLM
llm = CTransformers(
    model="model/llama-2-7b-chat.ggmlv3.q4_0.bin",
    model_type="llama",
    config={'max_new_tokens': 512, 'temperature': 0.8}
)

# --- THE BYPASS FIX ---
# This tricks Pydantic into letting the model run despite version mismatches
def dummy_method(*args, **kwargs): pass
for m in ['agenerate_prompt', 'apredict', 'apredict_messages', 'generate_prompt', 'predict', 'predict_messages']:
    if not hasattr(llm, m):
        setattr(llm, m, dummy_method)


# 3. Setup QA Chain
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=docsearch.as_retriever(search_kwargs={'k': 2}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg") or request.args.get("msg")
    if not msg: return "No message provided", 400
    
    print(f"User Query: {msg}")
    result = qa({"query": msg})
    print("Response:", result["result"])
    return str(result["result"])

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)