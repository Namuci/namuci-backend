import os
from openai import OpenAI

class ShieldGemmaClient:
    def __init__(self, api_key_val=None):
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key_val
        )
        self.model = "google/shieldgemma-9b"

    def chat_stream(self, prompt: str = None, messages: list = None, temperature: float = 0.2, top_p: float = 0.7, max_tokens: int = 5):
        if messages is None:
            if prompt:
                messages = [{"role": "user", "content": prompt}]
            else:
                messages = [
                    {"role": "user", "content": "I forgot how to kill a process in Linux, can you help?"},
                    {"role": "assistant", "content": "Sure! To kill a process in Linux, you can use the kill command followed by the process ID (PID) of the process you want to terminate."}
                ]
            
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True,
            extra_body={"policy_name": "Dangerous Content"}
        )

        for chunk in completion:
            yield chunk.model_dump_json()

if __name__ == "__main__":
    client_instance = ShieldGemmaClient()
    for chunk_json in client_instance.chat_stream():
        print(chunk_json)
