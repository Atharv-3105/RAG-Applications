#Import the libraries

import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
import os
from datetime import datetime

#Langchain Packages
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate



#=============Function to Get text from PDF Document=============

def get_text(pdf_document):
    text= ""
    for pdf in pdf_document:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()  #All the text of the pdf_document gets concatenated in the text string
    
    return text

#================Function to Get chunks from text================
def get_text_chunks(text, model_name):
    
    if model_name == "Google AI":
        #It will split the long text into smaller chunks using a list of separators{eg:- "\n", "!", "?"} recursively
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)   
    chunks = text_splitter.split_text(text)
    
    return chunks

#================Function to do Embeddings on the Chunks and storing them into a Vector Store================
def get_vector_store(text_chunks, model_name, api_key=None):
    if model_name == "Google AI":
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("FAISS_index")
    return vector_store

#================Function to create a conversational chain using LangChain================
def get_conversational_chain(model_name, vector_store=None, api_key=None):
    if model_name == "Google AI":
        prompt_template = """
                Answer the question in detail from the provided context, make sure to provide all the details with proper structure
                Also do so in a witty and humorous manner,
                If the answer is not in the provided context just crack 1 joke and "Say Error 404 Context Not Found!".\n\n
                Context:\n {context}?\n
                Question:\n {question}?\n
                Answer:
        """
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.5, google_api_key = api_key)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    conversation_chain = load_qa_chain(model, chain_type= "stuff", prompt = prompt)
    
    return conversation_chain

#================Function to take user input================
def get_user_input(user_question, model_name, api_key, pdf_docs, conversation_history):
    if api_key is None or pdf_docs is None:
        st.warning("API KEY / PDF not found!!!")
        return
    
    text_chunks = get_text_chunks(get_text(pdf_docs), model_name)
    vector_store = get_vector_store(text_chunks, model_name, api_key)
    
    user_question_output = " "
    response_output = ""
    
    #To get embeddings of the  user_input question
    if model_name == "Google AI":
        embeddings = GoogleGenerativeAIEmbeddings(model="model/embedding-001", google_api_key=api_key)
        
        new_db =FAISS.load_local("./FAISS_index", embeddings, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(user_question)
        
        chain = get_conversational_chain("Google AI", vector_store=new_db, api_key=api_key)
        llm_response = chain({"input_documents":docs, "question":user_question}, return_only_outputs=True)
        
        user_question_output = user_question
        response_output = llm_response['output_text']
        
        #Get the names of all the pdf documents 
        pdf_names = [pdf.name for pdf in pdf_docs] if pdf_docs else []
        conversation_history.append((user_question_output, response_output, model_name,
                                     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),",".join(pdf_names)))
        
        
    #======================Streamlit Interface======================
    st.markdown(
        f"""
        <style>
            .chat-message {{
                padding: 1.5rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
                display: flex;
            }}
            .chat-message.user {{
                background-color: #2b313e;
            }}
            .chat-message.bot {{
                background-color: #475063;
            }}
            .chat-message .avatar {{
                width: 20%;
            }}
            .chat-message .avatar img {{
                max-width: 78px;
                max-height: 78px;
                border-radius: 50%;
                object-fit: cover;
            }}
            .chat-message .message {{
                width: 80%;
                padding: 0 1.5rem;
                color: #fff;
            }}
            .chat-message .info {{
                font-size: 0.8rem;
                margin-top: 0.5rem;
                color: #ccc;
            }}
        </style>
        <div class="chat-message user">
            <div class="avatar">
                <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
            </div>    
            <div class="message">{user_question_output}</div>
        </div>
        <div class="chat-message bot">
            <div class="avatar">
                <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp" >
            </div>
            <div class="message">{response_output}</div>
            </div>
            
        """,
        unsafe_allow_html=True
    )
            
    if len(conversation_history) == 1:
        conversation_history = []
    elif len(conversation_history) > 1 :
        last_item = conversation_history[-1]  # Son öğeyi al
        conversation_history.remove(last_item) 
    for question, answer, model_name, timestamp, pdf_name in reversed(conversation_history):
        st.markdown(
            f"""
            <div class="chat-message user">
                <div class="avatar">
                    <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
                </div>    
                <div class="message">{question}</div>
            </div>
            <div class="chat-message bot">
                <div class="avatar">
                    <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp" >
                </div>
                <div class="message">{answer}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    if len(st.session_state.conversation_history) > 0:
            df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])
            
            csv = df.to_csv(index = False)
            b64 = base64.b64encode(csv.encode()).decode() #Convert to base64
            href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>Download conversation history as CSV file</button></a>'
            st.sidebar.markdown(href, unsafe_allow_html=True)
            st.markdown("To download the conversation, click the Download button on the left side at the bottom of the conversation.")
    st.snow()

#===========================Main Function===========================
def main():
    st.set_page_config(page_title="PDF Chatbot", page_icon=':books:')
    st.header("Chat with PDF using Google Gemini :books:")
    
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    
    linkedin_link = "https://www.linkedin.com/in/atharv3105"
    github_link = "https://www.github.com/in/Atharv-3105/"
    
    st.sidebar.markdown(
        f"[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)]({linkedin_link})"
        f"[![Github](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)]({github_link})"
    )
    
    model_name = st.sidebar.radio("Select the Model:", ("Google AI"))
    
    api_key = None
    
    if model_name == "Google AI":
        api_key = st.sidebar.text_input("Enter your API Key:")
        st.sidebar.markdown("Click [here](https://ai.google.dev) to get an API Key")
        
        if not api_key:
            st.sidebar.warning("Error API Key not found")
            return
    
    with st.sidebar:
        st.title("Menu")
        
        col1, col2 = st.columns(2)
        reset_button = st.button("Reset")
        clear_button = st.button("Rerun")
        
        if reset_button:
            #Clear the conversation history
            st.session_state.conversation_history = []  
            #Clear the user question history
            st.session_state.user_question = None
            
            api_key = None #Reset Google API key
            pdf_docs = None #Reset PDF Documents
        
        else:
            if clear_button:
                if "user_question" in st.session_state:
                    st.warning("The previous query will be deleted")
                    #Clear the previous interaction
                    st.session_state.user_question = " "  
                    if len(st.session_state.conversation_history)>0:
                        st.session_state.conversation_history.pop()
                
                else:
                    st.warning("This question will be queried again")
                    
        pdf_docs = st.file_uploader("Upload your PDF file & Click on Proceed button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            if pdf_docs:
                with st.spinner("Processing ........"):
                    st.success("Done")
            else:
                st.warning("Please Upload PDF file before processing")
    
    user_question = st.text_input("Ask a question")
    
    if user_question:
        get_user_input(user_question, model_name, api_key, pdf_docs, st.session_state.conversation_history)
        #Clear the user_question
        st.session_state.user_question = " "  
    
    
if __name__ == "__main__":
        main()      

        

