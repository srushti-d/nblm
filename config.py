"""config.py - one place to change models and settings."""

CHAT_MODEL = "llama3.2:3b"        # change after checking GPU memory
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 800                  # characters per chunk
CHUNK_OVERLAP = 150               # characters shared between chunks
TOP_K = 5                         # chunks retrieved per question
EMBED_BATCH = 32                  # chunks embedded per Ollama call

NUM_CTX = 8192                    # context window; lower to 4096 if slow or out of GPU memory
TEMPERATURE = 0.2                 # low = more factual answers
HISTORY_TURNS = 6                 # earlier chat messages sent with each question
