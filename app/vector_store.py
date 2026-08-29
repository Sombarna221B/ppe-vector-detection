import chromadb
from pathlib import Path
from app.embeddings import clip_embedder

BASE_DIR = Path(__file__).resolve().parents[1]
CHROMA_DIR = BASE_DIR / "chroma_db"

CHROMA_DIR.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = client.get_or_create_collection(
    name="ppe_violations"
)


def add_violation_to_vector_db(violation_id, image_path, metadata):
    image_embedding = clip_embedder.embed_image(image_path)

    document_text = (
        f"PPE violation. "
        f"Status: {metadata.get('status', '')}. "
        f"Missing primary PPE: {metadata.get('primary_missing', '')}. "
        f"Missing secondary PPE: {metadata.get('secondary_missing', '')}. "
        f"Timestamp: {metadata.get('timestamp', '')}."
    )

    collection.upsert(
        ids=[str(violation_id)],
        embeddings=[image_embedding],
        documents=[document_text],
        metadatas=[metadata]
    )

    return True


def search_violations(query, n_results=5):
    query_embedding = clip_embedder.embed_text(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return results


def get_total_violations_in_vector_db():
    return collection.count()

def clear_vector_db():
    """
    Clears all indexed violation embeddings from ChromaDB collection.
    Keeps the collection itself, but removes stored records.
    """
    data = collection.get()
    ids = data.get("ids", [])

    if ids:
        collection.delete(ids=ids)

    return len(ids)