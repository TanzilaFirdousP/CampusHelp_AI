
import hashlib

import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

PDF_PATH = "data/campus_handbook.pdf"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "campus_handbook"


# -----------------------------------------
# CAMPUS RETRIEVER
# -----------------------------------------

class CampusRetriever:

    def __init__(self, pdf_path):

        self.pdf_path = pdf_path

        # Handbook data
        self.text = ""
        self.chunks = []
        self.chunk_ids = []

        # Retrieval resources
        self.bm25 = None
        self.embedding_model = None
        self.chroma_client = None
        self.collection = None

        # Prepare data and indexes
        self.prepare_data()
        self.build_indexes()

    # -----------------------------------------
    # 1. HANDBOOK PREPARATION
    # -----------------------------------------

    def extract_text(self):

        reader = PdfReader(self.pdf_path)

        print(f"Total pages: {len(reader.pages)}")

        extracted_text = ""

        for page_number, page in enumerate(reader.pages, start=1):

            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

        return extracted_text

    def chunk_text(self, text):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )

        return splitter.split_text(text)

    def prepare_data(self):

        self.text = self.extract_text()

        self.chunks = self.chunk_text(self.text)

        self.chunk_ids = [
            f"chunk_{i}" for i in range(len(self.chunks))
        ]

        print("\nHandbook processed successfully!")
        print(f"Total chunks created: {len(self.chunks)}")

    # -----------------------------------------
    # 2. INDEX FINGERPRINT
    # -----------------------------------------

    def calculate_fingerprint(self):

        fingerprint_data = (
            self.text
            + MODEL_NAME
            + str(CHUNK_SIZE)
            + str(CHUNK_OVERLAP)
        )

        return hashlib.sha256(
            fingerprint_data.encode("utf-8")
        ).hexdigest()

    # -----------------------------------------
    # 3. BUILD RETRIEVAL INDEXES
    # -----------------------------------------

    def tokenize(self, text):

        return text.lower().split()

    def build_indexes(self):

        # Build BM25 index in memory
        tokenized_chunks = [
            self.tokenize(chunk) for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_chunks)

        print("\nBM25 index built successfully!")

        # Connect to persistent ChromaDB database
        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        fingerprint = self.calculate_fingerprint()

        # Get the existing collection, or create it
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "index_fingerprint": fingerprint
            }
        )

        # Check whether the stored index matches our current data
        existing_metadata = self.collection.metadata or {}

        existing_fingerprint = existing_metadata.get(
            "index_fingerprint"
        )

        existing_count = self.collection.count()

        index_is_valid = (
            existing_fingerprint == fingerprint
            and existing_count == len(self.chunks)
        )

        if index_is_valid:

            print("\nExisting ChromaDB index found!")
            print("Handbook and configuration unchanged.")
            print("Reusing stored embeddings.")

        else:

            print("\nChromaDB index needs to be built or updated.")

            # Remove the outdated collection
            self.chroma_client.delete_collection(
                name=COLLECTION_NAME
            )

            # Create a fresh collection
            self.collection = self.chroma_client.create_collection(
                name=COLLECTION_NAME,
                metadata={
                    "hnsw:space": "cosine",
                    "index_fingerprint": fingerprint
                }
            )

            # Load the embedding model
            print("\nLoading embedding model...")

            self.embedding_model = SentenceTransformer(MODEL_NAME)

            # Generate embeddings for all chunks
            embeddings = self.embedding_model.encode(
                self.chunks
            )

            # Store the chunks and their embeddings
            self.collection.upsert(
                ids=self.chunk_ids,
                documents=self.chunks,
                embeddings=embeddings.tolist()
            )

            print("New ChromaDB index created successfully!")

        # The model is also needed to embed future queries.
        # Load it even when we reuse an existing database.
        if self.embedding_model is None:

            print("\nLoading embedding model...")

            self.embedding_model = SentenceTransformer(MODEL_NAME)

        print("\n========== INDEX SUMMARY ==========")
        print(f"BM25 documents: {len(self.chunks)}")
        print(f"ChromaDB documents: {self.collection.count()}")

    # -----------------------------------------
    # 4. KEYWORD RETRIEVAL - BM25
    # -----------------------------------------

    def keyword_search(self, query, k=3):

        if k <= 0 or not self.chunks:
            return []

        tokenized_query = self.tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        top_indices = scores.argsort()[::-1][:k]

        results = []

        for index in top_indices:

            results.append({
                "id": self.chunk_ids[index],
                "text": self.chunks[index],
                "score": float(scores[index])
            })

        return results

    # -----------------------------------------
    # 5. SEMANTIC RETRIEVAL - CHROMADB
    # -----------------------------------------

    def semantic_search(self, query, k=3):

        if k <= 0 or self.collection.count() == 0:
            return []

        # Convert the query into an embedding
        query_embedding = self.embedding_model.encode(
            [query]
        ).tolist()

        # Retrieve the nearest matching chunks
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, self.collection.count())
        )

        retrieved_chunks = []

        for i in range(len(results["ids"][0])):

            retrieved_chunks.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks


    # -----------------------------------------
    # 6. HYBRID RETRIEVAL - RRF
    # -----------------------------------------

    def hybrid_search(self, query, k=3):

        if k <= 0:
            return []

        # Get the rankings from both retrieval methods
        keyword_results = self.keyword_search(query, k=3)

        semantic_results = self.semantic_search(query, k=3)

        # Store the combined RRF scores
        rrf_scores = {}

        # Store the chunk text using its ID
        chunk_lookup = {}

        # Process keyword rankings
        for rank, result in enumerate(keyword_results, start=1):

            chunk_id = result["id"]

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (60 + rank)
            )

            chunk_lookup[chunk_id] = result["text"]

        # Process semantic rankings
        for rank, result in enumerate(semantic_results, start=1):

            chunk_id = result["id"]

            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (60 + rank)
            )

            chunk_lookup[chunk_id] = result["text"]

        # Sort chunks by their combined RRF scores
        ranked_chunks = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        # Return the final top-k chunks
        results = []

        for chunk_id, score in ranked_chunks[:k]:

            results.append({
                "id": chunk_id,
                "text": chunk_lookup[chunk_id],
                "rrf_score": score
            })

        return results



# -----------------------------------------
# 7. TESTING ALL THREE RETRIEVAL METHODS
# -----------------------------------------

if __name__ == "__main__":

    retriever = CampusRetriever(PDF_PATH)
    query = "What is the minimum required attendance to appear for the end-semester examination?"

    # 1. Keyword search
    keyword_results = retriever.keyword_search(query, k=3)

    # 2. Semantic search
    semantic_results = retriever.semantic_search(query, k=3)

    # 3. Hybrid search
    hybrid_results = retriever.hybrid_search(query, k=3)

    # Display keyword results
    print("\n========== KEYWORD TOP 3 ==========")

    for rank, result in enumerate(keyword_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['id']}")
        print(f"BM25 Score: {result['score']}")
        print(f"Content:\n{result['text']}")

    # Display semantic results
    print("\n========== SEMANTIC TOP 3 ==========")

    for rank, result in enumerate(semantic_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['id']}")
        print(f"Cosine Distance: {result['distance']}")
        print(f"Content:\n{result['text']}")

    # Display hybrid results
    print("\n========== HYBRID TOP 3 ==========")

    for rank, result in enumerate(hybrid_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['id']}")
        print(f"RRF Score: {result['rrf_score']}")
        print(f"Content:\n{result['text']}")
