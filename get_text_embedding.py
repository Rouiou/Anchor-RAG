import os
import json
import time
from typing import List, Dict, Optional, Tuple
from openai import OpenAI, RateLimitError, BadRequestError
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

def get_openai_client(api_key: str, base_url: str) -> OpenAI:
    """获取 OpenAI 客户端"""
    if not api_key or not base_url:
        raise ValueError("api_key 和 base_url 必须显式传递！")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

def batch_get_embeddings(
    texts: List[str],
    batch_size: int = 16, # 建议默认值从 64 调低到 16，提高大文档处理稳定性
    api_key: str = None,
    base_url: str = None,
    embedding_model: str = None
) -> List[List[float]]:
    """批量获取文本嵌入，增加了长度截断和健壮性处理"""
    if not api_key or not base_url or not embedding_model:
        raise ValueError("api_key、base_url、embedding_model 必须显式传递！")
    
    all_embeddings = []
    client = get_openai_client(api_key, base_url)
    total = len(texts)
    
    if total == 0:
        return []

    # 1. 预处理：防止空字符串导致接口报错，并进行物理截断
    processed_texts = []
    for t in texts:
        # 如果是空或只有空格，填充占位符防止 API 报错
        safe_text = t.strip() if t and t.strip() else "Empty Content"
        # 关键修复：物理截断。
        # 大多数模型限制 512-1024 Token。这里按字符粗略截断，防止单条 400 错误。
        processed_texts.append(safe_text[:1200]) 

    iterator = range(0, total, batch_size)
    if total > 1:
        iterator = tqdm(iterator, desc="Embedding", unit="batch")

    for i in iterator:
        batch_texts = processed_texts[i:i + batch_size]
        retry_count = 0
        
        while True:
            try:
                response = client.embeddings.create(
                    model=embedding_model,
                    input=batch_texts
                )
                batch_embeddings = [embedding.embedding for embedding in response.data]
                all_embeddings.extend(batch_embeddings)
                break
            
            except RateLimitError as e:
                retry_count += 1
                wait_time = 10 * retry_count
                print(f"\n⚠️ 速率限制: 等待 {wait_time}s 后重试...")
                time.sleep(wait_time)
            
            except BadRequestError as e:
                
                if batch_size > 1:
                    print(f"\n❌ 批次请求过载(400)，正在自动降级到更小的 Batch...")
                    # 递归处理剩下的部分，但用更小的 batch
                    sub_embeddings = batch_get_embeddings(
                        batch_texts, batch_size=1, 
                        api_key=api_key, base_url=base_url, embedding_model=embedding_model
                    )
                    all_embeddings.extend(sub_embeddings)
                    break
                else:
                    print(f"\n❌ 单条文本依然触发 400 错误，跳过该节点。内容摘要: {batch_texts[0][:50]}")
                    # 跳过该条，填充零向量保持索引对齐
                    all_embeddings.append([0.0] * 1024) 
                    break
            
            except Exception as e:
                print(f"\n❌ 未知异常: {e}")
                time.sleep(2)
                break
                
    return all_embeddings

def get_text_embedding(
    texts: List[str],
    api_key: str = None,
    base_url: str = None,
    embedding_model: str = None,
    batch_size: int = 16 
) -> List[List[float]]:
    """接口函数"""
    return batch_get_embeddings(
        texts,
        batch_size=batch_size,
        api_key=api_key,
        base_url=base_url,
        embedding_model=embedding_model
    )