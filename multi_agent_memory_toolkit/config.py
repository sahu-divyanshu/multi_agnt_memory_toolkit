import os

# --- API ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEN_MODEL = os.environ.get("GEN_MODEL", "gemini-flash-latest")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "768"))

# --- Retry ---
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "5"))

# --- Working memory budgeting (Section 2) ---
CONTEXT_TOKEN_BUDGET = int(os.environ.get("CONTEXT_TOKEN_BUDGET", "2000"))
SUMMARIZE_AT_FRACTION = float(os.environ.get("SUMMARIZE_AT_FRACTION", "0.8"))  # trigger at 80% full

# --- Memory write / importance (Section 3, 4) ---
MIN_IMPORTANCE_TO_EXTRACT = float(os.environ.get("MIN_IMPORTANCE_TO_EXTRACT", "0.3"))
MEMORY_DECAY_HALF_LIFE_DAYS = float(os.environ.get("MEMORY_DECAY_HALF_LIFE_DAYS", "30"))

# --- Deadlock prevention (Section 9) ---
MAX_HANDOFF_ITERATIONS = int(os.environ.get("MAX_HANDOFF_ITERATIONS", "6"))

# --- Mixture of Agents (Section 8) ---
DEFAULT_NUM_PROPOSERS = int(os.environ.get("DEFAULT_NUM_PROPOSERS", "3"))

# --- Incident system ---
INCIDENT_MAX_TRIAGE_STEPS = int(os.environ.get("INCIDENT_MAX_TRIAGE_STEPS", "6"))

# --- Testing without spending quota ---
MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"
