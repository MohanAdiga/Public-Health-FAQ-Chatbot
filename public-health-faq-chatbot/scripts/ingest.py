"""Upload approved documents to an OpenAI vector store (File Search) and save its id to .env.

Usage:  python scripts/ingest.py
Re-run it whenever the approved documents change; it creates a fresh store and updates .env.
"""
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

files = sorted(p for p in (ROOT / "data" / "approved_content").iterdir() if p.suffix in {".md", ".txt", ".pdf", ".docx"})
if not files:
    raise SystemExit("No documents found in data/approved_content/")

client = OpenAI()
store = client.vector_stores.create(name="public-health-approved-content")
streams = [open(p, "rb") for p in files]
try:
    batch = client.vector_stores.file_batches.upload_and_poll(vector_store_id=store.id, files=streams)
finally:
    for s in streams:
        s.close()

print(f"Vector store: {store.id}")
print(f"Files: {batch.file_counts.completed} completed, {batch.file_counts.failed} failed")

env = ROOT / ".env"
text = env.read_text() if env.exists() else ""
if re.search(r"^VECTOR_STORE_ID=.*$", text, re.M):
    text = re.sub(r"^VECTOR_STORE_ID=.*$", f"VECTOR_STORE_ID={store.id}", text, flags=re.M)
else:
    text += f"\nVECTOR_STORE_ID={store.id}\n"
env.write_text(text)
print("Saved VECTOR_STORE_ID to .env")
