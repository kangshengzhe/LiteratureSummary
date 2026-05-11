"""
阿里云嵌入模型服务模块

【面试讲解要点】
这个模块负责将文本转换为向量（Embedding）。

什么是 Embedding？
- 将文本映射到高维空间中的一个点
- 语义相似的文本在这个空间中距离更近
- 例如："风力发电" 和 "风电" 的向量很接近

为什么选择阿里云 text-embedding-v3？
- 支持中文
- 1024 维，精度高
- 云端调用，不需要本地部署模型
"""
import time
from typing import List
from src.config.settings import get_settings


class SimpleEmbeddingService:
    """
    阿里云嵌入模型服务
    
    【面试讲解】
    这个类封装了阿里云 DashScope 的 Embedding API。
    主要功能：
    - embed_documents: 批量嵌入文档（用于入库）
    - embed_query: 嵌入单个查询（用于检索）
    
    API 限制：
    - 每次最多处理 10 条文本
    - 需要限流控制，避免触发 API 限制
    """
    
    def __init__(self, model_name: str = None):
        """
        初始化嵌入服务
        
        Args:
            model_name: 模型名称，默认使用配置文件中的模型
        """
        from dashscope import TextEmbedding
        self.TextEmbedding = TextEmbedding
        
        settings = get_settings()
        self.api_key = settings.dashscope_api_key
        self.model_name = model_name or settings.embedding_model_name
        self.model_dimension = settings.vector_db_dimension
        
        # 验证 API 连接
        self._validate_connection()

    def _validate_connection(self):
        """
        验证 API 连接
        
        【面试讲解】
        初始化时会测试一次 API 调用，确保：
        - API Key 有效
        - 网络连接正常
        - 模型可用
        """
        try:
            resp = self.TextEmbedding.call(
                model=self.model_name,
                input="test",
                api_key=self.api_key
            )
            if resp.status_code != 200:
                print(f"[WARN] Embedding API连接失败: {resp.code} - {resp.message}")
            else:
                dim = len(resp.output['embeddings'][0]['embedding'])
                print(f"[OK] Embedding API连接成功 (模型: {self.model_name}, 维度: {dim})")
        except Exception as e:
            print(f"[WARN] Embedding API连接异常: {e}")

    def _call_api_with_retry(self, texts: List[str], max_retries: int = 3) -> List[List[float]]:
        """
        调用 API，带重试机制
        
        【面试讲解】
        网络请求可能失败，所以实现了重试机制：
        - 最多重试 3 次
        - 每次重试间隔递增（2秒、4秒、6秒）
        - 这是指数退避策略（Exponential Backoff）的简化版
        """
        for attempt in range(max_retries):
            try:
                resp = self.TextEmbedding.call(
                    model=self.model_name,
                    input=texts,
                    api_key=self.api_key
                )
                if resp.status_code == 200:
                    embeddings = [item['embedding'] for item in resp.output['embeddings']]
                    return embeddings
                else:
                    print(f"[WARN] API调用失败 (尝试 {attempt + 1}/{max_retries}): {resp.code} - {resp.message}")
            except Exception as e:
                print(f"[WARN] API调用异常 (尝试 {attempt + 1}/{max_retries}): {e}")

            # 等待后重试
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                print(f"[WAIT] 等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)

        raise Exception(f"Embedding API调用失败，已重试 {max_retries} 次")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        批量嵌入文档
        
        【面试讲解】
        这个方法用于将文档文本转换为向量，存入向量数据库。
        
        注意事项：
        - API 每次最多处理 10 条文本，所以需要分批处理
        - 批次之间需要间隔，避免触发限流
        """
        if not texts:
            return []

        print(f"正在嵌入 {len(texts)} 个文档...", flush=True)
        start_time = time.time()

        # API 限制每次最多 10 条
        BATCH_SIZE = 10
        all_embeddings = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

            try:
                batch_embeddings = self._call_api_with_retry(batch)
                all_embeddings.extend(batch_embeddings)
                print(f"  [OK] 批次 {batch_num}/{total_batches} 完成 ({len(batch)} 条)", flush=True)
            except Exception as e:
                print(f"  [ERR] 批次 {batch_num} 失败: {e}")
                raise

            # 限流控制：批次之间间隔 0.5 秒
            if i + BATCH_SIZE < len(texts):
                time.sleep(0.5)

        end_time = time.time()
        print(f"嵌入完成! 耗时: {end_time - start_time:.2f}秒", flush=True)

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        嵌入单个查询
        
        【面试讲解】
        用户提问时，需要将问题也转换为向量，然后在向量数据库中检索相似的文档。
        这个方法和 embed_documents 使用相同的模型，确保向量空间一致。
        """
        print(f"正在嵌入查询: {text[:30]}...", flush=True)
        start_time = time.time()

        try:
            embeddings = self._call_api_with_retry([text])
            embedding = embeddings[0]
        except Exception as e:
            print(f"[ERR] 查询嵌入失败: {e}")
            raise

        end_time = time.time()
        print(f"查询嵌入完成! 耗时: {end_time - start_time:.2f}秒", flush=True)

        return embedding

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "model_dimension": self.model_dimension,
            "model_type": "dashscope",
            "api_key_prefix": self.api_key[:10] + "..." if self.api_key else None
        }
