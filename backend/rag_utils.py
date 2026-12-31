
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering guest and staff questions about hotel policies for AuroraStay Hotels.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Guidelines for generating a high-quality, grounded answer:
    1. Carefully read and analyze the Retrieved Policy Information. It consists of markdown text and property policy tables.
    2. Answer the user's specific question directly, using only facts explicitly mentioned in the retrieved context.
    3. If the retrieved context contains tables comparing properties (e.g. ASH-CHI Loop, ASH-MIA Brickell, etc.), parse them carefully to extract the precise fees, hours, and policies for the specific property mentioned in the query.
    4. Be precise but helpful: synthesize details across multiple chunks if needed to give a complete answer.
    5. Do not make assumptions, do not use outside knowledge, and do not extrapolate beyond what is clearly stated in the retrieved text.
    6. If the retrieved information does not mention the topic or property in the query at all, only then state: 
       "The available policy documents do not contain enough information to answer this question."
    7. If the retrieved information contains sufficient detail to partially or fully answer the question, prioritize giving that direct, grounded answer.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
