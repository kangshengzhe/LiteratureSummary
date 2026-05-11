# LiteratureSummary - 智能文献摘要与问答系统

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**基于 RAG 技术的学术文献智能分析平台，支持 PDF 文献上传、向量检索、智能问答和文献管理**

</div>

## 📋 项目简介

LiteratureSummary 是一个面向科研人员的智能文献分析系统，利用 RAG（检索增强生成）技术，帮助用户快速理解和分析学术文献。系统支持 PDF 文献上传、自动摘要生成、基于文献内容的智能问答等功能。

### 核心特性

- 📄 **PDF 文献解析**：支持批量上传 PDF 文献，自动提取文本内容
- 🔍 **智能向量检索**：基于 ChromaDB 的高效向量检索，支持语义相似度搜索
- 🤖 **RAG 问答系统**：结合检索和生成，提供准确的文献内容问答
- 📊 **重排序优化**：使用阿里云 qwen3-rerank 模型对检索结果进行重排序，提高准确性
- 📈 **系统评估**：集成 RAGAS 框架，支持 Faithfulness、Answer Relevancy 等指标评估
- 💾 **对话历史持久化**：支持保存和查询历史对话记录
- 📁 **文档管理**：支持文献的分类、标签和删除管理
- ⚡ **流式输出**：支持流式输出，提升用户体验

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            Streamlit 前端                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ 文件上传 │  │ 聊天界面 │  │ 文献管理 │  │ 历史记录 │  │ 系统评估 │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  └──────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            服务层 (Services)                            │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐         │
│  │ KnowledgeBase   │  │   RagService    │  │  ChatHistory    │         │
│  │   Service       │  │                 │  │   Service       │         │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘         │
│  ┌─────────────────┐                                                   │
│  │  RAGEvalService │                                                   │
│  │  (RAGAS 评估)   │                                                   │
│  └─────────────────┘                                                   │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            核心组件层                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │   Embedding  │  │   Vector     │  │   Rerank     │  │   RAGAS    │ │
│  │   Service    │  │   Store      │  │   Service    │  │   Eval     │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            数据层                                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                 │
│  │   ChromaDB   │  │   SQLite     │  │   文件系统   │                 │
│  │  (向量存储)  │  │  (对话历史)  │  │  (文献存储)  │                 │
│  └──────────────┘  └──────────────┘  └──────────────┘                 │
└─────────────────────────────────────────────────────────────────────────┘
```

## 🛠️ 技术栈

| 类别 | 技术 | 说明 |
|------|------|------|
| **前端** | Streamlit | 交互式 Web 界面 |
| **后端** | Python 3.10+ | 主要开发语言 |
| **AI 框架** | LangChain | LLM 应用开发框架 |
| **向量数据库** | ChromaDB | 向量存储和检索 |
| **关系数据库** | SQLAlchemy + SQLite | 对话历史持久化 |
| **嵌入模型** | 阿里云 text-embedding-v3 | 文本向量化 |
| **对话模型** | 阿里云 qwen-max | 大语言模型 |
| **重排序模型** | 阿里云 qwen3-rerank | 检索结果重排序 |
| **评估框架** | RAGAS | RAG 系统评估（Faithfulness、Relevancy 等） |
| **配置管理** | Pydantic Settings | 类型安全的配置管理 |

## 📦 安装部署

### 前置要求

- Python 3.10+
- 阿里云 DashScope API Key（[申请地址](https://dashscope.console.aliyun.com/)）

### 安装步骤

1. **克隆项目**
```bash
git clone https://github.com/yourusername/LiteratureSummary.git
cd LiteratureSummary
```

2. **创建虚拟环境**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **配置环境变量**
```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
DASHSCOPE_API_KEY=your_api_key_here
```

5. **启动应用**
```bash
streamlit run app.py
```

访问 `http://localhost:8501` 即可使用。

## 📁 项目结构

```
LiteratureSummary/
├── app.py                    # 应用入口
├── requirements.txt          # 依赖列表
├── .env.example             # 环境变量模板
├── .env                     # 环境变量（不提交）
├── .gitignore              # Git 忽略配置
├── README.md               # 项目说明
│
├── src/                    # 源代码目录
│   ├── config/            # 配置模块
│   │   ├── __init__.py
│   │   ├── settings.py    # 配置管理（Pydantic）
│   │   └── config_data.py # 兼容层
│   │
│   ├── models/            # 模型相关
│   │   └── simple_embedding.py
│   │
│   ├── services/          # 业务服务层
│   │   ├── knowledge_base.py    # 知识库服务
│   │   ├── rag.py               # RAG 服务
│   │   ├── rag_eval_service.py  # RAG 评估服务（RAGAS）
│   │   ├── rerank_service.py    # 重排序服务
│   │   ├── vector_stores.py     # 向量存储服务
│   │   └── literature_summarizer.py
│   │
│   ├── ui/                # UI 组件
│   │   ├── chat_interface.py
│   │   ├── eval_panel.py        # 评估面板
│   │   ├── file_upload.py
│   │   ├── history_panel.py
│   │   └── page_setup.py
│   │
│   └── utils/             # 工具函数
│       ├── debug_logger.py
│       └── performance_monitor.py
│
├── tests/                 # 测试目录
│   ├── test_chat_history.py
│   ├── test_cloud_api.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_knowledge_base.py
│   ├── test_local_embedding.py
│   └── test_rag_eval.py         # 评估模块测试
│
├── data/                  # 数据目录（不提交）
│   └── chat_history.db
│
├── chroma_db/            # 向量数据库（不提交）
└── literature_texts/     # 文献文本（不提交）
```

## 🔧 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `DASHSCOPE_API_KEY` | 阿里云 API Key | 必填 |
| `CHAT_MODEL_NAME` | 对话模型名称 | qwen-max |
| `EMBEDDING_MODEL_NAME` | 嵌入模型名称 | text-embedding-v3 |
| `RERANK_MODEL_NAME` | 重排序模型名称 | qwen3-rerank |
| `CHUNK_SIZE` | 文本分块大小 | 1500 |
| `TOP_K` | 检索返回文档数 | 10 |
| `DATABASE_URL` | 数据库连接URL | sqlite:///./data/chat_history.db |

### RAG 参数调优

- **CHUNK_SIZE**: 控制文本分块大小，较大的值保留更多上下文，但可能影响检索精度
- **TOP_K**: 检索返回的文档数量，增加可提高召回率，但会增加处理时间
- **RETRIEVAL_K**: 初始检索数量，用于重排序前的候选集

## 📊 核心功能

### 1. PDF 文献处理

```python
# 上传 PDF 文献
from src.services.knowledge_base import KnowledgeBaseService

kb_service = KnowledgeBaseService()
result = kb_service.upload_by_str(pdf_bytes, filename="paper.pdf")
```

### 2. RAG 问答

```python
# 基于文献的智能问答
from src.services.rag import RagService

rag = RagService()
for chunk in rag.answer_stream("这篇文献的主要贡献是什么？"):
    print(chunk, end="")
```

### 3. 对话历史管理

```python
# 保存对话历史
from src.services.chat_history import ChatHistoryService

history_service = ChatHistoryService()
history_service.save_message(session_id, "user", user_message)
history_service.save_message(session_id, "assistant", ai_response)
```

### 4. RAG 系统评估

```python
# 使用 RAGAS 框架评估 RAG 系统
from src.services.rag_eval_service import RAGEvalService

eval_service = RAGEvalService(rag_service)
summary = eval_service.evaluate_batch()

# 查看评估指标
print(f"Faithfulness: {summary.avg_faithfulness:.3f}")
print(f"Answer Relevancy: {summary.avg_answer_relevancy:.3f}")
print(f"Context Precision: {summary.avg_context_precision:.3f}")
print(f"Context Recall: {summary.avg_context_recall:.3f}")
```

## 🧪 测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试
pytest tests/test_knowledge_base.py

# 生成覆盖率报告
pytest --cov=src tests/
```

## 📈 性能指标

| 指标 | 数值 |
|------|------|
| PDF 解析速度 | ~100 页/秒 |
| 向量检索延迟 | <100ms |
| 端到端问答延迟 | 2-5 秒 |
| 支持的最大文献数 | 1000+ |

## 🔮 未来规划

- [x] RAG 系统评估（集成 RAGAS 框架）
- [ ] 支持更多文档格式（Word、Markdown）
- [ ] 实现 Hybrid Search（向量 + 关键词）
- [ ] 添加用户认证和权限管理
- [ ] 支持多语言文献
- [ ] 集成更多 LLM 模型
- [ ] 添加文献引用关系分析

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 👨‍💻 作者

**康胜哲** - [GitHub](https://github.com/yourusername)

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - LLM 应用开发框架
- [Streamlit](https://github.com/streamlit/streamlit) - Web 应用框架
- [ChromaDB](https://github.com/chroma-core/chroma) - 向量数据库
- [阿里云 DashScope](https://dashscope.aliyun.com/) - AI 模型服务

---

<div align="center">
如果这个项目对你有帮助，请给一个 ⭐️ 支持一下！
</div>
