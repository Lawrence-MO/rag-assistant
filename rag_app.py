import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import gradio as gr

# 加载环境变量
load_dotenv(dotenv_path="agent.env")

# ---- LLM 配置（DeepSeek）----
llm_api_key = os.getenv("API_KEY")
llm_base_url = os.getenv("API_URL")
llm_model = os.getenv("MODEL")

# ---- Embeddings 配置（SiliconFlow）----
emb_api_key = os.getenv("EMBEDDINGS_API_KEY")
emb_base_url = os.getenv("EMBEDDINGS_BASE_URL")
emb_model = os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-large-zh-v1.5")

if not llm_api_key:
    raise ValueError("请在 agent.env 中设置 API_KEY (DeepSeek)")
if not emb_api_key:
    raise ValueError("请在 agent.env 中设置 EMBEDDINGS_API_KEY (SiliconFlow)")

print("📂 正在加载文档...")
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader
from pathlib import Path

# 分别加载 PDF 和 PPTX
pdf_loader = DirectoryLoader(
    "./docs",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True
)
pdf_docs = pdf_loader.load()

ppt_loader = DirectoryLoader(
    "./docs",
    glob="**/*.pptx",          # 匹配 PPTX 文件
    loader_cls=UnstructuredPowerPointLoader,
    show_progress=True
)
ppt_docs = ppt_loader.load()

# 合并文档
docs = pdf_docs + ppt_docs
print(f"✅ 成功加载 PDF: {len(pdf_docs)} 页 + PPT: {len(ppt_docs)} 页")
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader, DirectoryLoader

load_dotenv(dotenv_path="agent.env")

# 检查必要的 API Key
emb_api_key = os.getenv("EMBEDDINGS_API_KEY")
if not emb_api_key:
    raise ValueError("请在 agent.env 中设置 EMBEDDINGS_API_KEY")

print("📂 正在加载文档...")

# 加载 PDF
pdf_loader = DirectoryLoader(
    "./docs",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True
)
pdf_docs = pdf_loader.load()

# 加载 PPTX
ppt_loader = DirectoryLoader(
    "./docs",
    glob="**/*.pptx",
    loader_cls=UnstructuredPowerPointLoader,
    show_progress=True
)
ppt_docs = ppt_loader.load()

# 合并
docs = pdf_docs + ppt_docs
print(f"✅ 成功加载 PDF: {len(pdf_docs)} 页 + PPT: {len(ppt_docs)} 页")
print(f"✅ 成功加载 {len(docs)} 页文档")

print("✂️ 正在分割文本...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
documents = text_splitter.split_documents(docs)
print(f"✅ 分割为 {len(documents)} 个文本块")

print("📊 正在生成向量嵌入（调用 SiliconFlow API）...")
import requests
from typing import List
from langchain_core.embeddings import Embeddings

# 自定义 SiliconFlow Embeddings 类
class SiliconFlowEmbeddings(Embeddings):
    def __init__(self):
        self.api_key = os.getenv("EMBEDDINGS_API_KEY")
        self.base_url = "https://api.siliconflow.cn/v1/embeddings"
        self.model = "BAAI/bge-large-zh-v1.5"   # 测试成功的模型
        if not self.api_key:
            raise ValueError("请在 agent.env 中设置 EMBEDDINGS_API_KEY")

    def _embed(self, text: str) -> List[float]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "input": text,
            "model": self.model
        }
        response = requests.post(self.base_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
        return data['data'][0]['embedding']

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

# 使用时：
embeddings = SiliconFlowEmbeddings()
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

print("🤖 初始化 LLM（DeepSeek）...")
llm = ChatOpenAI(
    model=llm_model,
    openai_api_key=llm_api_key,
    openai_api_base=llm_base_url,
    temperature=0
)

# 提示词模板
template = """你是一个环保知识问答助手。请基于以下上下文回答问题。如果不知道就说不知道。

上下文：
{context}

问题：{question}
答案："""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def answer_question(message, history):
    return rag_chain.invoke(message)

gr.ChatInterface(
    fn=answer_question,
    title="环保知识库问答助手",
    description="基于水质监测运维文档的智能问答系统"
).launch(share=True)