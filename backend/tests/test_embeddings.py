from src.embeddings_03 import generate_query_embedding

# embeddings = get_embedding_model()

text = "Tailwind CSS is a utility-first CSS framework."

vector = generate_query_embedding(text)

print("Embedding type:", type(vector))

print("Embedding dimensions:", len(vector))

print("First five values:", vector[:5])
