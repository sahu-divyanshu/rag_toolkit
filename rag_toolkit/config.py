import os

# --- API ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# gemini-flash-latest (the old default) returns HTTP 404 for some keys; gemini-2.5-flash is a stable model.
GEN_MODEL = os.environ.get("GEN_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "768"))  # gemini-embedding-001 supports truncation to this size

# --- Concurrency / backpressure ---
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))  # see Lecture-1 project note: free tier RPM is account-specific
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "5"))

# --- Retrieval ---
BM25_TOP_K = int(os.environ.get("BM25_TOP_K", "10"))
DENSE_TOP_K = int(os.environ.get("DENSE_TOP_K", "10"))
RRF_K = int(os.environ.get("RRF_K", "60"))  # standard RRF constant from the lecture notes
RERANK_TOP_K = int(os.environ.get("RERANK_TOP_K", "5"))
RETRIEVAL_CONFIDENCE_THRESHOLD = float(os.environ.get("RETRIEVAL_CONFIDENCE_THRESHOLD", "0.4"))

# --- Semantic cache ---
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.85"))

# --- Cross-encoder reranker ---
CROSS_ENCODER_MODEL = os.environ.get("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# --- Testing without spending quota / without internet access to model hubs ---
MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"
