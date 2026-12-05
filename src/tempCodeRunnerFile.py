if __name__ == "__main__":

    query = "What are JavaScript variables?"

    result = ask_question(query)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source)
