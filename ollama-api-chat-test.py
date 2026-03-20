import requests

response = requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "qwen3-coder:30b",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        "stream": False
    }
)

print(response.json())