"""
配置兼容层
为了保持向后兼容，此文件从新的 settings 模块导入配置
新代码请直接使用 from src.config.settings import get_settings
"""
import os
from src.config.settings import get_settings

# 加载配置
settings = get_settings()

# ===========================================
# 以下配置项保持向后兼容
# ===========================================

# 0. 阿里云 DashScope API Key 配置
DASHSCOPE_API_KEY = settings.dashscope_api_key

# 1. 文件去重配置
md5_path = settings.md5_path

# 2. Chroma 向量库配置
collection_name = settings.chroma_collection_name
persist_directory = settings.chroma_persist_dir

# 3. 文本分割配置
chunk_size = settings.chunk_size
chunk_overlap = settings.chunk_overlap
separators = settings.separators
max_split_char_number = settings.chunk_size

# 4. 向量检索配置
top_k = settings.top_k
retrieval_k = settings.retrieval_k

# 5. 嵌入模型配置
embedding_model_name = settings.embedding_model_name
embedding_model_path = settings.embedding_model_name
chat_model_name = settings.chat_model_name

# 6. 重排序模型配置
rerank_model_name = settings.rerank_model_name
rerank_top_k = settings.rerank_top_k

# 7. 模型性能配置
use_local_embedding = False
use_rerank = True

# 8. 向量库配置
vector_db_dimension = settings.vector_db_dimension

# 9. 会话配置
session_config = settings.get_session_config()

# 10. 相似度配置
SIMILARITY_THRESHOLD = settings.similarity_threshold

# 11. 文献全文存储配置
literature_dir = settings.literature_dir

# 12. 上下文长度配置
MAX_CONTEXT_CHARS = settings.max_context_chars
