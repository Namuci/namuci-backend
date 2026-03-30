from openai import OpenAI

class KimiClient:
    def __init__(self, api_key_val=None):
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key_val
        )
        self.model = "moonshotai/kimi-k2-instruct-0905"

    def chat_stream(self, prompt: str = None, messages: list = None, temperature: float = 0.6, top_p: float = 0.9, max_tokens: int = 4096):
        if messages is None:
            messages = [{"role": "user", "content": prompt or "Hello! how are you?"}]
            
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
    client_instance = KimiClient()
    for chunk_json in client_instance.chat_stream(prompt="Hello! how are you?"):
        print(chunk_json)
