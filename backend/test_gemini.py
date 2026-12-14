import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Show models that can create embeddings (we need one in Step 4)
print("Embedding models:")
for m in client.models.list():
    if "embedContent" in (m.supported_actions or []):
        print(" ", m.name)

# Test the chat model
response = client.models.generate_content(
    model=os.getenv("LLM_MODEL"),
    contents="Say hello in one short sentence.",
)
print("\nGemini says:", response.text)
