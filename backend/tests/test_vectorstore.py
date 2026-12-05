from backend.src.vectorstore_04 import load_vectorstore

vectorstore = load_vectorstore()

query = "Where is Tailwind CSS taught?"

results = vectorstore.similarity_search(query, k=5)

for i, document in enumerate(results):

    print(f"\nResult {i + 1}")

    print("Text:", document.page_content)

    print("Metadata:", document.metadata)
