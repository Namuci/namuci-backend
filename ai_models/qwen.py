from openai import OpenAI

class QwenClient:
    def __init__(self, api_key_val=None):
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key_val
        )
        self.model = "qwen/qwen3-coder-480b-a35b-instruct"

    def chat_stream(self, prompt: str = None, messages: list = None, temperature: float = 0.7, top_p: float = 0.8, max_tokens: int = 4096):
        if messages is None:
            messages = [{"role": "user", "content": prompt or "Hello, can you code for me?"}]
            
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True
        )

        for chunk in completion:
            yield chunk.model_dump_json()

if __name__ == "__main__":
    client_instance = QwenClient()
    for chunk_json in client_instance.chat_stream(prompt="Hello, can you code for me?"):
        print(chunk_json)
