import os
import numpy as np
import requests
from openai import OpenAI

# ================= 从环境变量读取 API Key（安全） =================
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not SILICONFLOW_API_KEY:
    raise ValueError("请设置环境变量 SILICONFLOW_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("请设置环境变量 DEEPSEEK_API_KEY")

# ================= 知识库（你可以替换成自己的论文内容） =================
raw_documents = [
    "PPO（Proximal Policy Optimization）是一种强化学习算法，由OpenAI于2017年提出。它的核心思想是通过限制每次更新的策略变化幅度来保持训练稳定性。",
    "我的毕业设计使用Unity3D和Python搭建了基于PPO的智能体训练环境，在迷宫导航任务中验证了算法效果。",
    "RAG（检索增强生成）是一种让大模型基于外部知识库回答的技术架构，包括检索（Retrieve）和生成（Generate）两个阶段。",
    "向量检索是指使用Embedding模型将文本转为数值向量，通过计算余弦相似度来找到语义上最相似的文本。"
]

# ================= 向量化函数（调用SiliconFlow） =================
def get_embedding(text):
    url = "https://api.siliconflow.cn/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "BAAI/bge-m3",
        "input": text
    }
    resp = requests.post(url, headers=headers, json=data)
    if resp.status_code != 200:
        raise Exception(f"Embedding API调用失败: {resp.text}")
    return resp.json()["data"][0]["embedding"]

# 预先计算所有知识库段落的向量
print("正在计算文档向量...")
chunk_vectors = [get_embedding(chunk) for chunk in raw_documents]
print(f"完成！共 {len(chunk_vectors)} 个文档块，向量维度: {len(chunk_vectors[0])}")

# ================= 相似度检索函数 =================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query, top_k=2):
    query_vec = get_embedding(query)
    scores = [cosine_similarity(query_vec, cv) for cv in chunk_vectors]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [raw_documents[i] for i in top_indices]

# ================= 调用DeepSeek生成回答 =================
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

def rag_answer(question):
    relevant_chunks = retrieve(question)
    context = "\n\n".join(relevant_chunks)
    
    prompt = f"""你是一个严格的AI助手。请只根据下列【参考内容】回答问题。如果参考内容里没有足够信息，请直接说“根据现有资料无法回答该问题”。

【参考内容】
{context}

【问题】
{question}

【回答】"""

    response = client.chat.completions.create(
        model="deepseek-chat",   # 注意：改成了 deepseek-chat，更稳定
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content

# ================= 测试运行 =================
if __name__ == "__main__":
    print("\n=== 向量检索版RAG问答系统 ====")
    while True:
        q = input("\n请输入问题（输入 q 退出）：")
        if q.lower() == 'q':
            break
        print("正在检索并生成答案...")
        ans = rag_answer(q)
        print(f"\n答案:\n{ans}")