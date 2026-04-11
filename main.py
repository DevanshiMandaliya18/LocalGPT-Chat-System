import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. SETUP MODELS
# Using Llama 3.2 as your local brain
llm = ChatOllama(model="llama3.2")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def start_application():
    # Use raw string r"" to fix the 'invalid escape sequence' error in your image
    file_path = r"D:\Local_AI_Project\data.pdf" 
    
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at {file_path}")
        return

    print("📄 Reading PDF...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # 2. SPLIT TEXT
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)

    # 3. CREATE VECTOR DB
    print("🧠 Building local memory...")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever()

    # 4. DEFINE THE LOGIC (The LCEL Method - very professional)
    template = """Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # This 'Chain' avoids the 'langchain.chains' module entirely
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("✅ System Ready! Ask a question.")
    while True:
        user_query = input("\nQuery: ")
        if user_query.lower() in ['exit', 'quit']: break
        
        print("🤔 Thinking...")
        response = rag_chain.invoke(user_query)
        print(f"\nAI: {response}")

if __name__ == "__main__":
    start_application()