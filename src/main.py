
from fastapi import FastAPI
import requests, os

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Claude API is running"}

@app.get("/chat")
def chat(q: str):
    res = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.getenv("ANTHROPIC_API_KEY"),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        },
        json={
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": q}
            ]
        }
    )
    return res.json()