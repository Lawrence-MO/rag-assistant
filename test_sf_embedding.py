import requests
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path="agent.env")

api_key = os.getenv("EMBEDDINGS_API_KEY")
if not api_key:
    raise ValueError("请在 agent.env 中设置 EMBEDDINGS_API_KEY")

url = "https://api.siliconflow.cn/v1/embeddings"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
payload = {
    "input": "测试文本",
    "model": "BAAI/bge-large-zh-v1.5"
}

print("发送请求到 SiliconFlow Embeddings API...")
response = requests.post(url, json=payload, headers=headers)

print("状态码:", response.status_code)
print("响应内容:")
print(response.text)