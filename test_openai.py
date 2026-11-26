from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()

# Connect to OpenAI
client = OpenAI()

# Send a test request
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "Explain AML in one sentence."}
    ]
)

print(response.choices[0].message.content)