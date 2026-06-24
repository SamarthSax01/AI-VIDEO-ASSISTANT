import os

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda,
)

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever,
)


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )


def format_docs(docs):
    return "\n\n".join(
        [doc.page_content for doc in docs]
    )


def build_rag_chain(transcript: str):

    vector_store = build_vector_store(transcript)

    retriever = get_retriever(
        vector_store,
        k=8
    )

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an expert meeting assistant.

Answer the user's question ONLY from the
provided meeting transcript context.

If the answer is not explicitly stated,
infer the answer from the context whenever possible.

Only if the context is completely unrelated, say:

"I could not find this information in the meeting transcript."

Always be concise and precise.

Context from meeting transcript:
{context}
""",
            ),
            ("human", "{question}"),
        ]
    )

    rag_chain = (
        {
            "context":
                retriever
                | RunnableLambda(format_docs),

            "question":
                RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def load_rag_chain():

    vector_store = load_vector_store()

    retriever = get_retriever(
        vector_store,
        k=8
    )

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an expert meeting assistant.

Answer the user's question ONLY from the
provided meeting transcript context.

If the answer is not explicitly stated,
infer the answer from the context whenever possible.

Only if the context is completely unrelated, say:

"I could not find this information in the meeting transcript."

Always be concise and precise.

Context from meeting transcript:
{context}
""",
            ),
            ("human", "{question}"),
        ]
    )

    rag_chain = (
        {
            "context":
                retriever
                | RunnableLambda(format_docs),

            "question":
                RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(
        rag_chain,
        question: str,
        title: str = "",
        summary: str = ""
):

    print(f"Question : {question}")

    q = question.lower()

    # Title questions
    if (
        "title" in q
        or "video title" in q
        or "name of this video" in q
    ):
        return title

    # Summary questions
    if (
        "summary" in q
        or "video about" in q
        or "main purpose" in q
        or "main points" in q
        or "overall message" in q
        or "gist" in q
        or "what is this video about" in q
    ):
        return summary

    # Speaker questions
    if (
        "speaker" in q
        or "speaker name" in q
        or "who is speaking" in q
    ):
        return (
            "The speaker's name was not "
            "explicitly mentioned in the transcript."
        )

    # Use RAG for everything else
    answer = rag_chain.invoke(question)

    print(f"answer : {answer}")

    return answer
