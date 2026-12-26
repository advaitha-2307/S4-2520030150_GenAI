
import os
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# STEP 1: Load course documents
# --------------------------------------------------

DATA_DIR = "data"

def load_documents():

    documents = []

    for filename in os.listdir(DATA_DIR):

        if filename.endswith(".txt"):

            filepath = os.path.join(DATA_DIR, filename)

            with open(filepath, "r", encoding="utf-8") as file:
                text = file.read()

            documents.append({
                "source": filename,
                "text": text
            })

    return documents


# --------------------------------------------------
# STEP 2: Clean documents
# --------------------------------------------------

def clean_text(text):

    text = text.replace("\x00", " ")
    text = " ".join(text.split())

    return text.strip()


# --------------------------------------------------
# STEP 3: Load Sentence Transformer model
# --------------------------------------------------

print("Loading Sentence Transformer model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")


# --------------------------------------------------
# STEP 4: Compare retrieval methods
# --------------------------------------------------

def compare_search():

    documents = load_documents()

    texts = [
        clean_text(document["text"])
        for document in documents
    ]

    names = [
        document["source"]
        for document in documents
    ]

    if not texts:
        print("No documents found in data folder.")
        return

    query = input("\nEnter a course-material query: ").strip()

    if not query:
        print("Please enter a valid query.")
        return

    # ----------------------------------------------
    # METHOD 1: SENTENCE TRANSFORMERS
    # ----------------------------------------------

    print("\nGenerating sentence embeddings...")

    doc_vectors = model.encode(
        texts,
        normalize_embeddings=True
    )

    query_vector = model.encode(
        [query],
        normalize_embeddings=True
    )

    embedding_scores = np.dot(
        doc_vectors,
        query_vector[0]
    )

    # ----------------------------------------------
    # METHOD 2: TF-IDF
    # ----------------------------------------------

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(texts)

    tfidf_query = vectorizer.transform([query])

    tfidf_scores = cosine_similarity(
        tfidf_query,
        tfidf_matrix
    )[0]

    # ----------------------------------------------
    # METHOD 3: BM25
    # ----------------------------------------------

    tokenized_docs = [
        text.lower().split()
        for text in texts
    ]

    bm25 = BM25Okapi(tokenized_docs)

    bm25_scores = bm25.get_scores(
        query.lower().split()
    )

    # ----------------------------------------------
    # STEP 5: Display results
    # ----------------------------------------------

    results = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    for method, scores in results:

        print("\n====================================")
        print(method, "RESULTS")
        print("====================================")

        ranked_indices = np.argsort(scores)[::-1][:3]

        for rank, index in enumerate(ranked_indices, start=1):

            print(
                f"Rank {rank}: {names[index]} "
                f"| Score = {scores[index]:.4f}"
            )


# --------------------------------------------------
# STEP 6: Main menu
# --------------------------------------------------

def main():

    while True:

        print("\n========== WEEK 13: EMBEDDINGS LAB ==========")

        print("1. Compare Sentence Transformers, TF-IDF and BM25")
        print("0. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            compare_search()

        elif choice == "0":

            print("Experiment completed. Goodbye!")
            break

        else:

            print("Invalid choice. Enter 0 or 1.")


# --------------------------------------------------
# STEP 7: Execute program
# --------------------------------------------------

if __name__ == "__main__":

    main()
