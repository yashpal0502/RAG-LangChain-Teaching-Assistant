from backend.src.vectorstore_04 import load_vectorstore

vectorstore = load_vectorstore()

questions = [
    "What are variables in JavaScript?",
    "Why are loops used in JavaScript?",
    "What are React Hooks?",
    "What does useState provide?",
    "How do we calculate the factorial of 5?",
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    results = vectorstore.similarity_search_with_score(question, k=10)

    for index, (doc, score) in enumerate(results, start=1):

        print(f"\nDocument {index}")
        print("Distance:", score)
        print("Video:", doc.metadata.get("title"))
        print("Timestamp:", doc.metadata.get("start"))
        print("Content:", doc.page_content)
