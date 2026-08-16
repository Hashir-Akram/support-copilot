import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KB_DIR = DATA_DIR / "kb"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
CUSTOMERS_PATH = DATA_DIR / "customers.json"
TICKETS_PATH = DATA_DIR / "tickets.json"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")

# Below this relevance score (0-1, higher = more relevant), the top KB match is treated
# as "not confident" and the agent is nudged to verify carefully or escalate rather than
# answer as if the article were a solid match. Tune against real traffic once you have it.
RETRIEVAL_CONFIDENCE_THRESHOLD = float(os.environ.get("RETRIEVAL_CONFIDENCE_THRESHOLD", "0.3"))

# Email notification settings — sent to the support team whenever a ticket is created.
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USERNAME = os.environ.get("SMTP_USERNAME", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
SMTP_USE_TLS = os.environ.get("SMTP_USE_TLS", "true").lower() != "false"
NOTIFICATION_FROM_EMAIL = os.environ.get("NOTIFICATION_FROM_EMAIL", "")
SUPPORT_TEAM_EMAIL = os.environ.get("SUPPORT_TEAM_EMAIL", "")
