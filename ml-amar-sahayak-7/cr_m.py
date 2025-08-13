import os
from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.chains import RetrievalQA

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# ------------------------------
# Step 0: Load HF token & model IDs
HF_TOKEN = os.environ.get("HF_TOKEN")
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"  # Chat/conversational model
ODIA_EN_MODEL_PATH = Path("odia_en_model")  # fine-tuned Odia↔English model
# ------------------------------

# Step 1: Load Chat LLM with streaming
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

# Step 2: Load FAISS vectorstore
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Step 3: Custom prompt template
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know. 
Do not make up answers. Only use the context provided.

Context: {context}
Question: {question}

Start the answer directly. No small talk.
"""

prompt = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(
    llm=load_chat_llm(HUGGINGFACE_REPO_ID),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

# ------------------------------
# Step 4: Load fine-tuned Marian Odia↔English model
tokenizer_mt = AutoTokenizer.from_pretrained(ODIA_EN_MODEL_PATH, local_files_only=True)
model_mt = AutoModelForSeq2SeqLM.from_pretrained(ODIA_EN_MODEL_PATH, local_files_only=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_mt.to(device)

# Translation helpers using fine-tuned model
def translate(text, direction="or_to_en"):
    """
    direction: "or_to_en" = Odia -> English
               "en_to_or" = English -> Odia
    """
    inputs = tokenizer_mt(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    outputs = model_mt.generate(**inputs, max_length=128)
    translated = tokenizer_mt.batch_decode(outputs, skip_special_tokens=True)
    return translated[0]

# Simple language detection: checks if text contains Odia Unicode
def is_odia(text):
    return any("\u0B00" <= c <= "\u0B7F" for c in text)

# ------------------------------
# Step 5: Run query (automatic detection + translation)
def ask_user(query: str):
    user_wrote_odia = is_odia(query)
    
    # Translate Odia -> English for QA
    query_in_english = translate(query, "or_to_en") if user_wrote_odia else query
    
    # Run QA chain
    response = qa_chain.invoke({"query": query_in_english})
    answer_in_english = response["result"]
    
    # Translate back to Odia if user wrote in Odia
    if user_wrote_odia:
        answer = translate(answer_in_english, "en_to_or")
    else:
        answer = answer_in_english

    return answer, response["source_documents"]

# ------------------------------
# Step 6: Main
if __name__ == "__main__":
    user_query = input("Write your query here: ")
    answer, sources = ask_user(user_query)

    print("\nRESULT:\n", answer)
    print("\nSOURCE DOCUMENTS:\n", sources)
