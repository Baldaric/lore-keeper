import streamlit as st
import os
from dotenv import load_dotenv

# RAG components
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Gemini LLM and Embeddings
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain

# --- Persistence and Key Setup ---

# 1. Define where the database will be saved
PERSIST_DIRECTORY = "dnd_vector_db"

# 2. Define the mandatory local PDF file name
LOCAL_PDF_FILENAME = "dnd_lore.txt"

# 3. Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# 4. Validation and Explicit Key Setting (Fix for credentials error)
if not GEMINI_API_KEY:
    pass

# Explicitly set the environment variable for LangChain to find easily
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY 

# --- End Persistence and Key Setup ---


# --- Core Functions ---

def get_gemini_llm():
    """Initializes and returns the Gemini LLM, passing the key directly."""
    # We pass the key explicitly to avoid the DefaultCredentialsError
    llm = GoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_API_KEY 
    )
    return llm

def get_gemini_embeddings():
    """Initializes and returns the Gemini Embeddings model, passing the key directly."""
    # We pass the key explicitly to the embeddings model as well
    embeddings = GoogleGenerativeAIEmbeddings(
        model="text-embedding-004",
        google_api_key=GEMINI_API_KEY
    )
    return embeddings


def process_pdf_and_create_vectorstore(pdf_source_path):
    """
    Handles the full RAG Indexing process: loads, chunks, embeds, and saves the vector store.
    
    Accepts the path to the PDF file (either uploaded temp file or local file).
    """
    st.info(f"⚔️ Processing PDF: Breaking down lore from {os.path.basename(pdf_source_path)}...")

    try:
        # Ensure that the TXT file uses UTF-8 encoding for best compatibility
        loader = TextLoader(pdf_source_path, encoding='utf-8')
        documents = loader.load()
        
        # 2. Split the text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        
        # 3. Create Vector Embeddings
        st.info("✨ Creating magic: Generating vector embeddings...")
        embeddings = get_gemini_embeddings()
        
        # 4. Store the vectors in ChromaDB and save to disk
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="dnd_rulebook_rag",
            persist_directory=PERSIST_DIRECTORY # Save the DB here!
        )
        
        # Ensure data is written to the disk
        vectorstore.persist() 

        st.success("🗺️ Lore indexed and saved successfully! Ready to chat.")
        return vectorstore
        
    except Exception as e:
        st.error(f"An error occurred during indexing: {e}")
        return None


# app.py (Replace your existing get_qa_chain function entirely)

def get_qa_chain(vectorstore):
    """
    Creates the Conversational Retrieval RAG chain with memory.
    """
    # 1. Setup the Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 2. Setup the LLM
    llm = get_gemini_llm()

    # 3. Setup the Memory Component
    # We use a window memory to remember the last 4 turns (2 user questions + 2 AI answers)
    memory = ConversationBufferWindowMemory(
        memory_key='chat_history', 
        return_messages=True, 
        k=4 # Keeps the last 4 messages in memory
    )
    
    # 4. Create the Conversational RAG Chain
    # This chain automatically manages history and combines the steps
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        # This is a flag that tells the chain to condense the history first
        condense_question_llm=llm, 
        # Optional: Add a system prompt here if you want to define the chatbot's persona
        # chain_type="stuff" is used by default in this chain when memory is active
    )
    
    return qa_chain

# --- Streamlit UI Code ---

def main():
    """
    The main function to run the Streamlit application.
    """
    st.set_page_config(page_title="D&D Lore Chatbot (RAG)", layout="centered")
    st.title("🧙‍♂️ D&D Lore Keeper (RAG Chatbot)")

    # Check for API Key at startup
    if not GEMINI_API_KEY:
        st.warning("⚠️ **GEMINI_API_KEY** not found! Please add it to your `.env` file to enable the chatbot.")
        return # Stop execution if no key is present

    # --- Initialization and Persistence Check ---
    if 'vectorstore' not in st.session_state:
        # Check 1: Try to load from the existing persistence folder
        if os.path.exists(PERSIST_DIRECTORY):
            st.info("Loading existing D&D Lore Keeper from disk...")
            embeddings = get_gemini_embeddings()
            st.session_state['vectorstore'] = Chroma(
                persist_directory=PERSIST_DIRECTORY,
                embedding_function=embeddings,
                collection_name="dnd_rulebook_rag"
            )
            st.success("Existing D&D Lore loaded! Start chatting.")
            
        # Check 2: If persistence folder doesn't exist, check for the local PDF
        elif os.path.exists(LOCAL_PDF_FILENAME):
            st.info(f"Local file '{LOCAL_PDF_FILENAME}' found. Indexing for the first time...")
            st.session_state['vectorstore'] = process_pdf_and_create_vectorstore(LOCAL_PDF_FILENAME)
        
        # Final fallback: Prompt user to put a file in the directory
        else:
            st.info(f"Please place your main D&D PDF as '{LOCAL_PDF_FILENAME}' in the script directory.")
            st.session_state['vectorstore'] = None
    # --- End Initialization and Persistence Check ---
    
    
    # 2. Sidebar is simplified, as the main file is auto-loaded
    with st.sidebar:
        st.header("Lore Status")
        db_status = "✅ Ready to Chat" if st.session_state.get('vectorstore') else "❌ Awaiting PDF Index"
        st.markdown(f"**Status:** {db_status}")
        st.markdown(f"**Source File:** `{LOCAL_PDF_FILENAME}`")

        # Optional: Button to re-index the file if it has been updated
        if st.session_state.get('vectorstore'):
            if st.button("Re-Index/Update Lore", key="reindex_button"):
                st.session_state['vectorstore'] = process_pdf_and_create_vectorstore(LOCAL_PDF_FILENAME)


    # --- Chat Interface Logic ---

    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display initial prompt if not ready
    if 'vectorstore' not in st.session_state or st.session_state['vectorstore'] is None:
        return 

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle user input
    if prompt := st.chat_input("Ask about your D&D lore..."):
        
        # 1. Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. Generate the RAG answer
        with st.spinner("Casting a Divination Spell..."):
            
            # --- CRITICAL CHANGE 1: Create chain only once OR outside the prompt loop ---
            # For simplicity in Streamlit, we will create it inside the loop for now, 
            # but we will call it differently.
            qa_chain = get_qa_chain(st.session_state['vectorstore'])
            
            # --- CRITICAL CHANGE 2: The input structure is different ---
            # The ConversationalRetrievalChain expects the user input as 'question'
            response = qa_chain({"question": prompt})
            
            # The final generated text is stored under the 'answer' key, not 'result'
            full_response = response['answer'] # <--- Changed from 'result' to 'answer'
        # 3. Add assistant response
        with st.chat_message("assistant"):
            st.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})

# This ensures the 'main' function runs when you start the Streamlit app
if __name__ == '__main__':
    main()