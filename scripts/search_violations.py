import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from app.vector_store import search_violations


def main():
    query = input("Enter violation search query: ")

    results = search_violations(query, n_results=5)

    print("\nSearch Results")
    print("-" * 50)

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not ids:
        print("No results found.")
        return

    for i, violation_id in enumerate(ids):
        print(f"\nResult {i + 1}")
        print("ID:", violation_id)
        print("Distance:", distances[i] if i < len(distances) else "N/A")
        print("Document:", documents[i] if i < len(documents) else "N/A")

        metadata = metadatas[i] if i < len(metadatas) else {}

        print("Timestamp:", metadata.get("timestamp"))
        print("Status:", metadata.get("status"))
        print("Primary Missing:", metadata.get("primary_missing"))
        print("Secondary Missing:", metadata.get("secondary_missing"))
        print("Image Path:", metadata.get("image_path"))


if __name__ == "__main__":
    main()