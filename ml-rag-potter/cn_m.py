import os
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.chains import RetrievalQA

# ---------------------------
# Load HuggingFace token
# ---------------------------
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError(
        "HF_TOKEN not found in environment variables. "
        "Set it using `$env:HF_TOKEN='your_token_here'` on Windows PowerShell or "
        "`export HF_TOKEN='your_token_here'` on Linux/Mac."
    )

HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

# ---------------------------
# Load Chat LLM with streaming
# ---------------------------
def load_chat_llm(model_name):
    endpoint_llm = HuggingFaceEndpoint(
        repo_id=model_name,
        task="conversational",
        temperature=0.3,
        max_new_tokens=512,
        huggingfacehub_api_token=HF_TOKEN
    )
    return ChatHuggingFace(
        llm=endpoint_llm,
        streaming=True,
        callbacks=[StreamingStdOutCallbackHandler()]
    )

llm_model = load_chat_llm(HUGGINGFACE_REPO_ID)

# ---------------------------
# Custom prompt template
# ---------------------------
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know. Do not make up an answer.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""

prompt = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# ---------------------------
# Absolute path to FAISS database
# ---------------------------
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
DB_FAISS_PATH = os.path.join(ROOT_DIR, "vectorstore", "db_faiss")

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# ---------------------------
# Create RetrievalQA chain
# ---------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm_model,
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

# ---------------------------
# Bot query function
# ---------------------------
def ask_bot(user_query: str) -> str:
    try:
        response = qa_chain.invoke({"query": user_query})
        return response["result"]
    except Exception as e:
        return f"Error querying the bot: {e}"

# ---------------------------
# Optional CLI test
# ---------------------------
if __name__ == "__main__":
    user_query = input("Write Query Here: ")
    print("\nRESULT:\n", ask_bot(user_query))
