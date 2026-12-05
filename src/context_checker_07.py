from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama

from config import LLM_MODEL


class ContextAssessment(BaseModel):

    sufficient: bool = Field(
        description="Whether the retrieved context is sufficient to answer the question."
    )

    reason: str = Field(description="A brief explanation of the decision.")


def get_context_evaluator():

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    structured_llm = llm.with_structured_output(ContextAssessment, method="json_schema")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
            You are an AI teaching assistant for a web development course.

            Answer the user's question using only the provided context.

            RULES:

            1. Use the retrieved context as your primary and only
            source of factual information.

            2. Do not invent facts, examples, function names,
            methods, or technical concepts.

            3. If the context does not contain a specific detail,
            do not guess or generate it.

            4. Explain concepts in simple and beginner-friendly language.

            5. Keep answers focused on the user's exact question.

            6. Avoid unnecessary explanations or unrelated information.

            7. Use code examples only when they are supported
            by the context.

            8. If the context does not contain enough information,
            clearly state that the information is unavailable
            in the provided course material.

            Return a brief reason for your decision.
            """,
            ),
            (
                "human",
                """
            Question:
            {question}

            Context:
            {context}
            """,
            ),
        ]
    )

    return prompt | structured_llm
