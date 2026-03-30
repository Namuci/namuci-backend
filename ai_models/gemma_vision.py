import requests, json


class GemmaVisionClient:
    def __init__(self, api_key_val=None):
        self.api_key = api_key_val
        self.url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "google/gemma-3-27b-it"

    def chat_stream(self, prompt: str = None, messages: list = None):
        if messages is None:
            messages = [{"role": "user", "content": prompt or "What is in this image? images/image.png"}]
            
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True
        }

        r = requests.post(self.url, headers=headers, json=payload, stream=True)

        for l in r.iter_lines():
            if l and l.startswith(b"data: ") and l != b"data: [DONE]":
                try:
                    yield l[6:].decode("utf-8")
                except:
                    pass

if __name__ == "__main__":
    client_instance = GemmaVisionClient()
    for chunk_json in client_instance.chat_stream(prompt="What is in this image? images/image.png"):
        print(chunk_json)
