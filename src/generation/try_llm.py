from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads GROQ_API_KEY from .env
client = Groq()
resp = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "In one sentence, what is a 10-K filing?"}],
    temperature=0,
)
print(resp.choices[0].message.content)