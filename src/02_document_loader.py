import json
from pathlib import Path

from langchain_core.documents import Document

root_dir = Path(__file__).resolve().parent.parent

json_dir = root_dir / "data" / "jsons"


def load_documents():
    documents = []

    json_files = list(json_dir.glob("*.json"))

    for json_file in json_files:

        with open(json_file, "r", encoding="utf-8") as f:
            content = json.load(f)

        chunks = content["chunks"]

        for chunk in chunks:
            document = Document(
                page_content=chunk["text"],
                metadata={
                    "number": chunk["number"],
                    "title": chunk["title"],
                    "start": chunk["start"],
                    "end": chunk["end"],
                },
            )

            documents.append(document)

    return documents


if __name__ == "__main__":

    docs = load_documents()

    print("Total Documents:", len(docs))

    print(docs[:5])
