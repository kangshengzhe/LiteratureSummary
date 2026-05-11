"""
重排序模型服务模块

【面试讲解要点】
这个模块实现了检索结果的重排序（Reranking）。

什么是重排序？
- 初始检索（向量检索）返回的结果可能不是最优的
- 重排序模型会对这些结果进行二次排序，提高准确率
- 重排序模型通常比嵌入模型更精准，但速度更慢

为什么需要重排序？
- 向量检索是近似匹配，可能返回一些不太相关的结果
- 重排序可以过滤掉这些结果，提高准确率
- 这是"召回-精排"两阶段检索的经典架构
"""
import time
from typing import List, Tuple, Dict, Any
from src.config.settings import get_settings


class RerankService:
    """
    重排序模型服务
    
    【面试讲解】
    使用阿里云 qwen3-rerank 模型进行重排序。
    
    工作流程：
    1. 接收用户查询和候选文档列表
    2. 调用重排序 API
    3. 返回按相关性排序的文档列表
    
    与嵌入模型的区别：
    - 嵌入模型：将文本转换为向量，用于快速检索
    - 重排序模型：直接判断查询和文档的相关性，更精准但更慢
    """
    
    def __init__(self, api_key: str = None):
        settings = get_settings()
        self.api_key = api_key or settings.dashscope_api_key
        self.model_name = settings.rerank_model_name
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
    def rerank_documents(self, 
                        query: str, 
                        documents: List[str], 
                        top_k: int = None) -> List[Tuple[int, float, str]]:
        """
        对文档进行重排序
        
        【面试讲解】
        这是重排序的核心方法。
        
        Args:
            query: 用户查询
            documents: 候选文档列表
            top_k: 返回前 k 个结果
            
        Returns:
            [(文档索引, 相关性分数, 文档内容), ...]
        """
        settings = get_settings()
        
        if top_k is None:
            top_k = settings.rerank_top_k
            
        if not documents:
            return []
            
        print(f"[RERANK] 正在使用 {self.model_name} 进行重排序...")
        print(f"[RERANK] 查询: {query[:50]}...")
        print(f"[RERANK] 文档数量: {len(documents)}, top_k: {top_k}")
        
        start_time = time.time()
        
        try:
            import dashscope
            dashscope.api_key = self.api_key

            # 调用重排序 API
            response = dashscope.TextReRank.call(
                model=self.model_name,
                query=query,
                documents=documents[:50],  # API 限制最多 50 条
                top_n=min(top_k, len(documents)),
                return_documents=True
            )

            if response.status_code == 200:
                rerank_results = response.output.results

                # 整理结果
                sorted_results = []
                for item in rerank_results:
                    doc_index = item.index
                    score = item.relevance_score
                    doc_text = documents[doc_index] if doc_index < len(documents) else ""
                    sorted_results.append((doc_index, score, doc_text))

                end_time = time.time()
                print(f"[RERANK] 重排序完成! 耗时: {end_time - start_time:.2f}秒")
                if sorted_results:
                    print(f"[RERANK] 最高分数: {max(score for _, score, _ in sorted_results):.4f}")

                return sorted_results
            else:
                print(f"[RERANK] 重排序API调用失败: {response.status_code}")
                print(f"[RERANK] 错误信息: {response.message}")
                # 失败时返回原始顺序
                return [(i, 0.5, doc) for i, doc in enumerate(documents)]

        except Exception as e:
            print(f"[RERANK] 重排序过程中发生错误: {e}")
            # 异常时返回原始顺序
            return [(i, 0.5, doc) for i, doc in enumerate(documents)]
    
    def rerank_with_scores(self, 
                          query: str, 
                          documents: List[str], 
                          top_k: int = None) -> List[Tuple[str, float]]:
        """
        重排序并返回文档和分数（简化接口）
        
        Returns:
            [(文档内容, 相关性分数), ...]
        """
        results = self.rerank_documents(query, documents, top_k)
        return [(doc, score) for _, score, doc in results]
    
    def get_rerank_stats(self) -> Dict[str, Any]:
        """获取重排序统计信息"""
        settings = get_settings()
        return {
            "model_name": self.model_name,
            "api_key_prefix": self.api_key[:10] + "..." if self.api_key else None,
            "top_k": settings.rerank_top_k
        }
