from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
# Import text splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Import OpenAI embeddings
from langchain_openai import OpenAIEmbeddings
# Import FAISS vector store
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
# Import PromptTemplate
from langchain_core.prompts import PromptTemplate
# Load environment variables
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser



# Load .env file
load_dotenv()

# YouTube Video ID
video_id = "X8F9JfCUWrs"

try:    

    # Create YouTube Transcript API object
    yt = YouTubeTranscriptApi()

    # Fetch transcript
    transcript_list = yt.fetch(video_id,languages=["en"])

    # Convert transcript objects to text
    transcript = " ".join(item.text for item in transcript_list)

    # Print transcript
    # print(transcript)

    # Split transcript into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

    # Create chunks
    chunks = splitter.create_documents([transcript])

    # Print total chunks
    # print(f"Total Chunks: {len(chunks)}")

    # Create embeddings model
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Create FAISS vector store
    vector_store = FAISS.from_documents(chunks,embeddings)

    print("Vector Store Created Successfully")

    #print(vector_store.index_to_docstore_id)

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4",temperature=0.6)

    # Create prompt template
    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        Context:{context}

        Question:{question}
        """,
        input_variables=["context", "question"]
    )

    #Function to convert retrieved docs into text
    def format_docs(docs):
         context_text = "\n\n".join( doc.page_content for doc in docs )
         return context_text 
    
    # Output parser 
    parser = StrOutputParser()
    
    
    # Parallel chain 
    parallel_chain = RunnableParallel({ 
        "context": retriever | RunnableLambda(format_docs), 
        "question": RunnablePassthrough()
    }) 
    
    
    # Main RAG Chain 
    main_chain = ( parallel_chain | prompt | llm | parser ) 
    
    # Take user question 
    question = input("Ask your question: ")
    
     # Run chain 
    response = main_chain.invoke(question)
    
     # Print answer 
    print("\nAnswer:") 
    print(response)


except TranscriptsDisabled:
    print("Transcripts are disabled.")

except Exception as e:
    print(e)