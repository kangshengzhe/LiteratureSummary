"""
向量存储服务模块

【面试讲解要点】
这个模块负责：
1. 初始化 ChromaDB 向量数据库
2. 提供向量检索功能
3. 管理嵌入模型

向量数据库是 RAG 的核心组件，它将文本转换为向量，并支持高效的相似度检索。
"""
from typing import List, Any
from langchain_chroma import Chroma
from src.config.settings import get_settings
from src.models.simple_embedding import SimpleEmbeddingService


class VectorStoreService:
    """
    向量存储服务类
    
    【面试讲解】
    这个类封装了 ChromaDB 的操作：
    - 初始化向量数据库
    - 提供检索器接口
    - 管理嵌入模型
    
    为什么需要封装？
    - 统一接口，方便替换底层数据库
    - 隐藏实现细节
    - 提供额外功能（如获取模型信息）
    """
    
    def __init__(self, embedding=None, use_local_embedding=True):
        """
        初始化向量存储服务
        
        Args:
            embedding: 自定义嵌入模型
            use_local_embedding: 是否使用本地嵌入模型（实际是调用云端API）
        """
        settings = get_settings()
        
        # 初始化嵌入服务
        if use_local_embedding or embedding is None:
            self.embedding_service = SimpleEmbeddingService()
            # 创建适配器，让 Chroma 可以使用我们的嵌入服务
            self.embedding = self._create_embedding_adapter()
        else:
            self.embedding = embedding
            self.embedding_service = None

        # 初始化 ChromaDB
        self.vector_store = Chroma(
            collection_name=settings.chroma_collection_name,  # 集合名称
            embedding_function=self.embedding,  # 嵌入函数
            persist_directory=settings.chroma_persist_dir,  # 持久化目录
            collection_metadata={
                "hnsw:space": "cosine",  # 使用余弦相似度
                "dimension": settings.vector_db_dimension  # 向量维度
            },
        )

    def _create_embedding_adapter(self):
        """
        创建嵌入适配器
        
        【面试讲解】
        ChromaDB 需要特定接口的嵌入函数（embed_documents, embed_query），
        我们的 SimpleEmbeddingService 接口不完全匹配，所以需要一个适配器。
        这是设计模式中的适配器模式（Adapter Pattern）。
        """
        class LocalEmbeddingAdapter:
            def __init__(self, embedding_service):
                self.embedding_service = embedding_service
            
            def embed_documents(self, texts):
                """批量嵌入文档"""
                return self.embedding_service.embed_documents(texts)
            
            def embed_query(self, text):
                """嵌入单个查询"""
                return self.embedding_service.embed_query(text)
        
        return LocalEmbeddingAdapter(self.embedding_service)

    def get_retriever(self):
        """
        获取检索器
        
        【面试讲解】
        检索器是 LangChain 的标准接口，支持 similarity_search 等方法。
        k 参数控制返回的文档数量。
        """
        settings = get_settings()
        return self.vector_store.as_retriever(
            search_kwargs={"k": settings.top_k}
        )

    def get_embedding_info(self):
        """获取嵌入模型信息（用于前端展示）"""
        settings = get_settings()
        try:
            return {
                "model_path": settings.embedding_model_name,
                "model_dimension": settings.vector_db_dimension,
                "model_type": "dashscope"
            }
        except Exception as e:
            return {"error": str(e)}
