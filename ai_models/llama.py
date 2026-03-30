import requests, base64

class LlamaClient:
    def __init__(self, api_key_val=None):
        self.api_key = api_key_val
        self.url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "meta/llama-4-maverick-17b-128e-instruct"

    def chat_stream(self, prompt: str = None, messages: list = None, max_tokens: int = 512, temperature: float = 1.00, top_p: float = 1.00, frequency_penalty: float = 0.00, presence_penalty: float = 0.00):
        if messages is None:
            messages = [{"role": "user", "content": prompt or "Hello How are you?"}]
            
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "stream": True
        }

        response = requests.post(self.url, headers=headers, json=payload, stream=True)

        for line in response.iter_lines():
            if line and line.startswith(b"data: ") and line != b"data: [DONE]":
                yield line[6:].decode("utf-8")

if __name__ == "__main__":
    client_instance = LlamaClient()
    for chunk_json in client_instance.chat_stream(prompt="Hello How are you?"):
        print(chunk_json)
