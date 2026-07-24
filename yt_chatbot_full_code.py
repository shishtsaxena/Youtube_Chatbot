# Import transcript API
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

    llm = ChatOpenAI(model="gpt-3.5-turbo",temperature=0.6)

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

    #question = "list all the name of the projects of this video"
    question = input("Ask your question: ")


    # Retrieve top 4 relevant chunks
    docs = retriever.invoke(question)

    for doc in docs:
        print(doc.page_content)
        print("\n")

    # Combine retrieved chunks into one context
    context = "\n\n".join(doc.page_content for doc in docs)

    #print(context)

    final_prompt = prompt.invoke({"context": context,"question": question})

    # Ask LLM
    response = llm.invoke(final_prompt)

    print(response.content)


except TranscriptsDisabled:
    print("Transcripts are disabled.")

except Exception as e:
    print(e)