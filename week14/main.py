
import os
import re
import uuid
from pathlib import Path

from pymongo import MongoClient


# --------------------------------------------------
# STEP 1: Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "course_rag_lab"
COLLECTION_NAME = "course_chunks"

CHUNK_SIZE = 120
OVERLAP = 30


# --------------------------------------------------
# STEP 2: Load documents
# --------------------------------------------------

def load_documents():

    documents = []

    print("\nLoading documents...")

    for file_path in DATA_DIR.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "source": file_path.name,
            "text": text
        })

        print("Loaded:", file_path.name)

    return documents


# --------------------------------------------------
# STEP 3: Clean text
# --------------------------------------------------

def clean_text(text):

    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# STEP 4: Split documents into chunks
# --------------------------------------------------

def split_into_chunks(text, chunk_size=120, overlap=30):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# STEP 5: Prepare chunks and metadata
# --------------------------------------------------

def prepare_chunks():

    all_chunks = []

    documents = load_documents()

    print("\nCleaning and chunking documents...")

    for document in documents:

        cleaned_text = clean_text(document["text"])

        pieces = split_into_chunks(
            cleaned_text,
            CHUNK_SIZE,
            OVERLAP
        )

        for number, piece in enumerate(pieces):

            all_chunks.append({
                "id": str(uuid.uuid4()),
                "source": document["source"],
                "chunk_number": number,
                "text": piece
            })

    return all_chunks


# --------------------------------------------------
# STEP 6: Store chunks in MongoDB
# --------------------------------------------------

def save_chunks_to_mongodb(chunks):

    client = None

    try:

        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000
        )

        # Test MongoDB connection
        client.admin.command("ping")

        database = client[DATABASE_NAME]

        collection = database[COLLECTION_NAME]

        # Clear previous experiment data
        collection.delete_many({})

        # Insert new chunks
        if chunks:

            collection.insert_many(chunks)

        print("\nMongoDB connection successful!")

        print("Database:", DATABASE_NAME)

        print("Collection:", COLLECTION_NAME)

        print("Total chunks stored:", len(chunks))

    except Exception as error:

        print("\nMongoDB connection failed!")

        print("Make sure MongoDB Community Server is installed and running.")

        print("Error:", error)

    finally:

        if client is not None:
            client.close()


# --------------------------------------------------
# STEP 7: Display chunk information
# --------------------------------------------------

def display_chunks(chunks):

    print("\n========== CHUNK DETAILS ==========")

    for chunk in chunks:

        print("\nSource:", chunk["source"])

        print("Chunk Number:", chunk["chunk_number"])

        print("Chunk ID:", chunk["id"])

        print("Word Count:", len(chunk["text"].split()))

        print("Content:", chunk["text"][:200], "...")

    print("\nTotal chunks created:", len(chunks))


# --------------------------------------------------
# STEP 8: Main function
# --------------------------------------------------

def main():

    print("\n========== WEEK 14: INGESTION PIPELINE ==========")

    if not DATA_DIR.exists():

        print("Data folder not found!")

        return

    chunks = prepare_chunks()

    if not chunks:

        print("No documents found in the data folder.")

        return

    display_chunks(chunks)

    save_chunks_to_mongodb(chunks)

    print("\nIngestion pipeline completed.")


# --------------------------------------------------
# STEP 9: Execute program
# --------------------------------------------------

if __name__ == "__main__":

    main()
