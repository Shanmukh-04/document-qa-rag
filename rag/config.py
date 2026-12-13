"""Settings shared across the pipeline."""

# all-MiniLM-L6-v2 ignores everything past 256 tokens, so a chunk must stay
# short enough to be embedded in full. 800 characters of English prose is
# well under that (denser text is re-split by token count, see chunking.py).
# The overlap keeps sentences on a boundary retrievable.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Embedding and retrieval.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4

# Answer generation.
# The 0.5B model is about three times faster but less accurate (14 of 18 against
# 18 of 18 in evaluation/answer_eval.py). For accuracy use Qwen2.5-1.5B-Instruct.
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 200
# Chunks scoring below this are not shown to the model. In the evaluation,
# off-topic questions scored at most 0.09 and answerable ones at least 0.27.
MIN_SCORE = 0.15

# Upload limit of the web app, per file.
MAX_FILE_SIZE = "20mb"
