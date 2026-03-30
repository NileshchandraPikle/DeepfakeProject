import os, requests

headers = {
    "x-api-key": os.getenv("ANTHROPIC_API_KEY"),
    "anthropic-version": "2023-06-01",
    "content-type": "application/json"
}

res = requests.post(
    "https://api.anthropic.com/v1/messages",
    headers=headers,
    json={
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 50,
        "messages": [
            {"role": "user", "content": "Say hello in one line"}
        ]
    }
)

print(res.json())