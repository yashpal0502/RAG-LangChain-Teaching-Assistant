from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama

from config import LLM_MODEL


class ContextAssessment(BaseModel):

    sufficient: bool = Field(
        description="Whether the context contains enough information to answer the complete question."
    )

    reason: str = Field(
        description="Explain why the context is sufficient or insufficient."
    )


def get_context_evaluator():

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    parser = PydanticOutputParser(pydantic_object=ContextAssessment)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                You are a context sufficiency evaluator for a RAG-based teaching assistant.

                Your task is to determine whether the provided context contains enough
                relevant information to answer the user's question.

                Follow these rules:

                1. Evaluate the information actually present in the context.
                2. The context does NOT need to contain a complete textbook explanation.
                3. A short definition, relevant fact, formula, example, or explanation
                can be sufficient.
                4. Do not demand additional examples or explanations if the question
                can already be answered using the available information.
                5. Do not reject context merely because it is brief.
                6. If the context directly or indirectly answers the question,
                mark it as sufficient.
                7. Mark it insufficient only when the relevant information is genuinely
                missing or unrelated to the question.
                8. If the context provides a formula, mathematical expression,
                or calculation method that can be directly applied to answer
                the question, mark the context as sufficient.
                9. The context does not need to explicitly contain the final
                calculated result if it provides all the necessary information
                to derive that result.

                Return your assessment in the required structured format.

                {format_instructions}
                """,
            ),
            (
                "human",
                """
            Question:
            {question}

            Retrieved Context:
            {context}
            """,
            ),
        ]
    )

    prompt = prompt.partial(format_instructions=parser.get_format_instructions())

    evaluator = prompt | llm | parser

    return evaluator
