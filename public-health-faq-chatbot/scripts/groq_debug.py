import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
)

print("Models available to your key:")
for model_id in sorted(m.id for m in client.models.list().data):
    print("  -", model_id)

print()
for name in [os.getenv("ANSWER_MODEL"), os.getenv("CLASSIFIER_MODEL"), os.getenv("MODERATION_MODEL")]:
    try:
        r = client.chat.completions.create(
            model=name,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=20,
        )
        print("OK  ", name, "->", (r.choices[0].message.content or "")[:40])
    except Exception as e:
        print("FAIL", name, "->", type(e).__name__, getattr(e, "message", e))