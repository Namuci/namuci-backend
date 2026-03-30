from openai import OpenAI

class DeepSeekClient:
    def __init__(self, api_key_val=None):
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key_val
        )
        self.model = "deepseek-ai/deepseek-v3.1-terminus"

    def chat_stream(self, prompt: str = None, messages: list = None, temperature: float = 0.2, top_p: float = 0.7, max_tokens: int = 8192):
        if messages is None:
            messages = [{"role": "user", "content": prompt or "Hello! how are you?"}]
            
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"thinking": True}},
            stream=True
        )

        for chunk in completion:
            yield chunk.model_dump_json()

if __name__ == "__main__":
    client_instance = DeepSeekClient()
    for chunk_json in client_instance.chat_stream(prompt="What is the capital of France?"):
        print(chunk_json)
