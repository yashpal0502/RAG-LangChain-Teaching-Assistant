from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama

from .config import LLM_MODEL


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
                (
                    "system",
                    """
                You are a context sufficiency evaluator for a RAG-based teaching assistant.

                Your task is ONLY to determine whether the retrieved context contains
                enough information to answer the user's question.

                You are NOT generating the final answer.

                Evaluate the following information:
                - Video title
                - Video number
                - Start and end timestamps
                - Transcript content

                RULES:

                1. Use ONLY the provided context. Never use pretrained knowledge
                or information outside the retrieved documents.

                2. Do not require an exact sentence match. Relevant information
                can be expressed in different words.

                3. For conceptual questions:
                If the transcript contains a relevant definition, explanation,
                or example, mark the context as sufficient.

                4. For WHERE questions:
                If the topic appears in the transcript and the video title,
                video number, or other metadata identifies its location,
                mark the context as sufficient.

                5. For WHEN questions:
                If the relevant transcript contains start or end timestamps
                that identify when the topic is discussed, mark it sufficient.

                6. For questions about a specific example or implementation:
                Check whether the retrieved transcript contains that example
                or implementation.

                7. Information can be combined from multiple retrieved documents.

                8. Do not reject context simply because it lacks an exact timestamp,
                exact wording, or a direct answer sentence.

                9. Mark the context insufficient ONLY when the retrieved information
                genuinely does not contain enough evidence to answer the question.

                10. For questions asking when something is "introduced", "first taught"
                or "first mentioned": mark the context sufficient if it contains ANY
                mention of the topic with a timestamp. The answer will report the
                earliest mention found. Do not require proof that it is the very first
                time the topic appears in the whole course.

                Return a brief reason for your decision.
                """,
                )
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
