# 智能菜谱问答助手 RAG 系统实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个基于RAG技术的智能菜谱问答系统，支持菜谱检索、智能问答、流式输出

**Architecture:** 采用模块化RAG架构，分为数据准备、索引构建、检索优化、生成集成四大模块。使用FAISS向量数据库+BGE嵌入模型+混合检索策略。

**Tech Stack:** Python 3.12+, FAISS, LangChain, BGE embedding, OpenAI compatible LLM API

---

## File Structure

```
project_root/
├── config.py                      # 配置管理模块
├── main.py                       # 主程序入口
├── requirements.txt              # 依赖列表
├── rag_modules/
│   ├── __init__.py
│   ├── data_preparation.py       # 数据准备模块
│   ├── index_construction.py     # 索引构建模块
│   ├── retrieval_optimization.py  # 检索优化模块
│   └── generation_integration.py  # 生成集成模块
└── vector_index/                  # 向量索引缓存目录
```

---

## Task 1: 项目基础配置

**Files:**
- Create: `requirements.txt`
- Create: `config.py`

- [ ] **Step 1: Create requirements.txt**

```txt
langchain==0.3.26
langchain-huggingface==0.3.1
langchain-text-splitters==0.3.8
langchain-unstructured==0.1.6
langchain-community==0.3.27
faiss-cpu>=1.7.0
unstructured==0.18.11
Markdown==3.8.2
sentence-transformers>=3.0.0
lazy_loader==0.4
rank_bm25==0.2.2
openai>=1.86.0,<2.0.0
python-dotenv>=1.0.0
```

Run: `echo "requirements.txt created"`

- [ ] **Step 2: Create config.py**

```python
"""配置管理模块"""
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class RAGConfig:
    """RAG系统配置类"""
    # 路径配置
    data_path: str = "data/cook/dishes"  # 菜谱数据文件夹路径
    index_save_path: str = "./vector_index"  # 向量索引保存路径

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"  # 嵌入模型名称
    llm_model: str = "glm-4.7-flash-free"  # LLM模型名称

    # 检索配置
    top_k: int = 3  # 检索返回数量

    # 生成配置
    temperature: float = 0.1  # 生成温度
    max_tokens: int = 2048  # 最大token数

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "RAGConfig":
        """从字典创建配置"""
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__annotations__})

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "data_path": self.data_path,
            "index_save_path": self.index_save_path,
            "embedding_model": self.embedding_model,
            "llm_model": self.llm_model,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


DEFAULT_CONFIG = RAGConfig()
```

- [ ] **Step 3: Verify config.py**

Run: `python -c "from config import RAGConfig, DEFAULT_CONFIG; print('Config OK')"`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt config.py
git commit -m "feat: add project configuration and requirements"
```

---

## Task 2: 数据准备模块

**Files:**
- Create: `rag_modules/__init__.py`
- Create: `rag_modules/data_preparation.py`

- [ ] **Step 1: Create rag_modules/__init__.py**

```python
"""RAG模块包"""
from rag_modules.data_preparation import DataPreparationModule
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.retrieval_optimization import RetrievalOptimizationModule
from rag_modules.generation_integration import GenerationIntegrationModule

__all__ = [
    "DataPreparationModule",
    "IndexConstructionModule",
    "RetrievalOptimizationModule",
    "GenerationIntegrationModule",
]
```

- [ ] **Step 2: Create data_preparation.py (Part 1: Constants and Metadata)**

```python
"""数据准备模块 - 文档加载、元数据增强、Markdown结构分块"""
import hashlib
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

# 分类映射
CATEGORY_MAPPING = {
    'meat_dish': '荤菜',
    'vegetable_dish': '素菜',
    'soup': '汤品',
    'dessert': '甜品',
    'breakfast': '早餐',
    'staple': '主食',
    'aquatic': '水产',
    'condiment': '调料',
    'drink': '饮品'
}
CATEGORY_LABELS = list(CATEGORY_MAPPING.values())

# 难度映射
DIFFICULTY_MAPPING = {
    1: '非常简单',
    2: '简单',
    3: '中等',
    4: '困难',
    5: '非常困难'
}
DIFFICULTY_LABELS = list(DIFFICULTY_MAPPING.values())


class DataPreparationModule:
    """数据准备模块"""

    def __init__(self, data_path: str):
        """初始化数据准备模块

        Args:
            data_path: 菜谱文件夹路径
        """
        self.data_path = Path(data_path)
        self._documents: List[Document] = []
        self._chunks: List[Document] = []
        self._parent_child_map: Dict[str, Document] = {}

    @staticmethod
    def get_supported_categories() -> List[str]:
        """获取支持的分类标签"""
        return CATEGORY_LABELS

    @staticmethod
    def get_supported_difficulties() -> List[str]:
        """获取支持的难度标签"""
        return DIFFICULTY_LABELS

    def load_documents(self) -> List[Document]:
        """加载所有Markdown菜谱文件"""
        self._documents = []
        markdown_files = list(self.data_path.rglob("*.md"))

        for file_path in markdown_files:
            try:
                content = file_path.read_text(encoding="utf-8")
                category = self._extract_category(file_path)
                dish_name = file_path.stem
                difficulty = self._extract_difficulty(content)
                parent_id = self._compute_parent_id(content)

                metadata = {
                    "source": str(file_path),
                    "parent_id": parent_id,
                    "doc_type": "parent",
                    "category": category,
                    "dish_name": dish_name,
                    "difficulty": difficulty,
                }
                doc = Document(page_content=content, metadata=metadata)
                self._documents.append(doc)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

        return self._documents

    def _extract_category(self, file_path: Path) -> str:
        """从文件路径提取分类"""
        parts = file_path.parts
        for key in CATEGORY_MAPPING.keys():
            if key in parts:
                return CATEGORY_MAPPING[key]
        return "未知"

    def _extract_difficulty(self, content: str) -> Optional[str]:
        """从内容提取难度等级"""
        import re
        match = re.search(r'预估烹饪难度[：:]*(★+)', content)
        if match:
            stars = match.group(1)
            return DIFFICULTY_MAPPING.get(len(stars))
        return None

    def _compute_parent_id(self, content: str) -> str:
        """计算父文档的唯一标识"""
        return hashlib.md5(content.encode()).hexdigest()

    def chunk_documents(self) -> List[Document]:
        """按Markdown标题结构分块"""
        self._chunks = []
        self._parent_child_map = {}

        headers_to_split_on = [
            ("#", "Header1"),
            ("##", "Header2"),
            ("###", "Header3"),
        ]

        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            return_each_line=False,
        )

        for doc in self._documents:
            splits = splitter.split_text(doc.page_content)

            for idx, chunk in enumerate(splits):
                chunk_id = str(uuid.uuid4())
                chunk.metadata = {
                    **doc.metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "doc_type": "child",
                    "parent_id": doc.metadata["parent_id"],
                }
                self._chunks.append(chunk)
                self._parent_child_map[chunk_id] = doc

        return self._chunks

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        """根据子块获取父文档（去重）

        Args:
            child_chunks: 子块列表

        Returns:
            父文档列表（去重）
        """
        parent_ids = set()
        parents = []

        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if parent_id and parent_id not in parent_ids:
                parent_ids.add(parent_id)
                parent = self._parent_child_map.get(chunk.metadata.get("chunk_id"))
                if parent:
                    parents.append(parent)

        return parents

    def get_statistics(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        if not self._documents:
            return {"total_docs": 0, "total_chunks": 0, "categories": {}}

        categories = {}
        for doc in self._documents:
            cat = doc.metadata.get("category", "未知")
            categories[cat] = categories.get(cat, 0) + 1

        return {
            "total_docs": len(self._documents),
            "total_chunks": len(self._chunks),
            "categories": categories,
        }

    def filter_documents_by_category(self, category: str) -> List[Document]:
        """按分类过滤文档

        Args:
            category: 分类名称

        Returns:
            符合条件的文档
        """
        return [doc for doc in self._documents if doc.metadata.get("category") == category]

    def filter_documents_by_difficulty(self, difficulty: str) -> List[Document]:
        """按难度过滤文档

        Args:
            difficulty: 难度等级

        Returns:
            符合条件的文档
        """
        return [doc for doc in self._documents if doc.metadata.get("difficulty") == difficulty]
```

- [ ] **Step 3: Run test for data_preparation module**

Create test file `tests/test_data_preparation.py`:

```python
"""测试数据准备模块"""
import pytest
from pathlib import Path
from rag_modules.data_preparation import DataPreparationModule, CATEGORY_LABELS, DIFFICULTY_LABELS


def test_supported_categories():
    categories = DataPreparationModule.get_supported_categories()
    assert "荤菜" in categories
    assert "素菜" in categories


def test_supported_difficulties():
    difficulties = DataPreparationModule.get_supported_difficulties()
    assert "简单" in difficulties


def test_load_documents():
    module = DataPreparationModule("data/cook/dishes")
    docs = module.load_documents()
    assert len(docs) > 0


def test_chunk_documents():
    module = DataPreparationModule("data/cook/dishes")
    module.load_documents()
    chunks = module.chunk_documents()
    assert len(chunks) > 0
```

Run: `pytest tests/test_data_preparation.py -v`

- [ ] **Step 4: Commit**

```bash
git add rag_modules/__init__.py rag_modules/data_preparation.py tests/test_data_preparation.py
git commit -m "feat: implement data preparation module with markdown chunking"
```

---

## Task 3: 索引构建模块

**Files:**
- Create: `rag_modules/index_construction.py`

- [ ] **Step 1: Create index_construction.py**

```python
"""索引构建模块 - 向量嵌入、FAISS索引构建与持久化"""
import pickle
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


class IndexConstructionModule:
    """索引构建模块"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./vector_index"):
        """初始化索引构建模块

        Args:
            model_name: 嵌入模型名称
            index_save_path: 索引保存路径
        """
        self.model_name = model_name
        self.index_save_path = Path(index_save_path)
        self.index_save_path.mkdir(parents=True, exist_ok=True)
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._vectorstore: Optional[FAISS] = None

    def setup_embeddings(self) -> None:
        """初始化嵌入模型"""
        self._embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def build_vector_index(self, chunks: List[Document]) -> FAISS:
        """构建向量索引

        Args:
            chunks: 文档块列表

        Returns:
            FAISS向量存储
        """
        if self._embeddings is None:
            self.setup_embeddings()

        self._vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self._embeddings,
        )
        return self._vectorstore

    def save_index(self) -> None:
        """保存索引到磁盘"""
        if self._vectorstore is None:
            raise ValueError("No index to save. Build or load an index first.")

        self._vectorstore.save_local(str(self.index_save_path))

    def load_index(self) -> Optional[FAISS]:
        """从磁盘加载索引

        Returns:
            FAISS向量存储，如果不存在返回None
        """
        index_file = self.index_save_path / "index.faiss"
        if not index_file.exists():
            return None

        if self._embeddings is None:
            self.setup_embeddings()

        self._vectorstore = FAISS.load_local(
            str(self.index_save_path),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        return self._vectorstore

    def add_documents(self, new_chunks: List[Document]) -> None:
        """向现有索引添加文档

        Args:
            new_chunks: 新文档块
        """
        if self._vectorstore is None:
            raise ValueError("No index exists. Build or load an index first.")

        self._vectorstore.add_documents(new_chunks)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """相似度搜索

        Args:
            query: 查询文本
            k: 返回数量

        Returns:
            相似文档列表
        """
        if self._vectorstore is None:
            raise ValueError("No index exists. Build or load an index first.")

        return self._vectorstore.similarity_search(query, k=k)
```

- [ ] **Step 2: Run test for index_construction module**

Create test file `tests/test_index_construction.py`:

```python
"""测试索引构建模块"""
import pytest
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.data_preparation import DataPreparationModule


def test_build_and_save_index():
    # 准备数据
    data_module = DataPreparationModule("data/cook/dishes")
    data_module.load_documents()
    chunks = data_module.chunk_documents()

    # 构建索引
    index_module = IndexConstructionModule(
        model_name="BAAI/bge-small-zh-v1.5",
        index_save_path="./vector_index_test"
    )
    vectorstore = index_module.build_vector_index(chunks)

    assert vectorstore is not None
    assert index_module._vectorstore is not None

    # 保存索引
    index_module.save_index()

    # 验证保存的文件
    import os
    assert os.path.exists("./vector_index_test/index.faiss")


def test_load_index():
    index_module = IndexConstructionModule(
        model_name="BAAI/bge-small-zh-v1.5",
        index_save_path="./vector_index_test"
    )
    vectorstore = index_module.load_index()
    assert vectorstore is not None


def test_similarity_search():
    index_module = IndexConstructionModule(
        model_name="BAAI/bge-small-zh-v1.5",
        index_save_path="./vector_index_test"
    )
    index_module.load_index()

    results = index_module.similarity_search("可乐鸡翅怎么做", k=2)
    assert len(results) > 0
```

Run: `pytest tests/test_index_construction.py -v`

- [ ] **Step 3: Commit**

```bash
git add rag_modules/index_construction.py tests/test_index_construction.py
git commit -m "feat: implement index construction module with FAISS"
```

---

## Task 4: 检索优化模块

**Files:**
- Create: `rag_modules/retrieval_optimization.py`

- [ ] **Step 1: Create retrieval_optimization.py**

```python
"""检索优化模块 - 混合检索、RRF重排、元数据过滤"""
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS


class RetrievalOptimizationModule:
    """检索优化模块"""

    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """初始化检索优化模块

        Args:
            vectorstore: FAISS向量存储对象
            chunks: 文档块列表
        """
        self._vectorstore = vectorstore
        self._chunks = chunks
        self._vector_retriever = None
        self._bm25_retriever = None

    def setup_retrievers(self) -> None:
        """初始化向量检索器和BM25检索器"""
        self._vector_retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        self._bm25_retriever = BM25Retriever.from_documents(
            self._chunks,
            k=5
        )

    def _reciprocal_rank_fusion(self, results_list: List[List[Document]], k: int = 60) -> List[Document]:
        """RRF重排算法

        Args:
            results_list: 多个检索结果列表
            k: 平滑参数

        Returns:
            融合后的文档列表
        """
        doc_scores: Dict[str, float] = {}

        for results in results_list:
            for rank, doc in enumerate(results):
                doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                doc_scores[doc_id] += 1 / (k + rank + 1)

        # 按分数排序
        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # 获取完整文档
        doc_map = {doc.metadata.get("chunk_id", doc.page_content[:50]): doc for doc in self._chunks}
        fused_docs = [doc_map[doc_id] for doc_id, _ in sorted_docs if doc_id in doc_map]

        return fused_docs

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """混合检索（向量+BM25+RRF）

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            检索结果列表
        """
        if self._vector_retriever is None or self._bm25_retriever is None:
            self.setup_retrievers()

        vector_results = self._vector_retriever.invoke(query)
        bm25_results = self._bm25_retriever.invoke(query)

        fused_results = self._reciprocal_rank_fusion([vector_results, bm25_results])

        return fused_results[:top_k]

    def metadata_filtered_search(
        self,
        query: str,
        filters: Dict[str, Any],
        top_k: int = 3
    ) -> List[Document]:
        """元数据过滤检索

        Args:
            query: 查询文本
            filters: 元数据过滤器
            top_k: 返回数量

        Returns:
            过滤后的检索结果
        """
        # 先进行混合检索
        all_results = self.hybrid_search(query, top_k=top_k * 2)

        # 应用过滤器
        filtered_results = []
        for doc in all_results:
            match = True
            for key, value in filters.items():
                doc_value = doc.metadata.get(key)
                if isinstance(value, list):
                    if doc_value not in value:
                        match = False
                        break
                else:
                    if doc_value != value:
                        match = False
                        break
            if match:
                filtered_results.append(doc)

        return filtered_results[:top_k] if filtered_results else all_results[:top_k]
```

- [ ] **Step 2: Run test for retrieval_optimization module**

Create test file `tests/test_retrieval_optimization.py`:

```python
"""测试检索优化模块"""
import pytest
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.data_preparation import DataPreparationModule
from rag_modules.retrieval_optimization import RetrievalOptimizationModule


@pytest.fixture
def setup_modules():
    data_module = DataPreparationModule("data/cook/dishes")
    data_module.load_documents()
    chunks = data_module.chunk_documents()

    index_module = IndexConstructionModule(
        model_name="BAAI/bge-small-zh-v1.5",
        index_save_path="./vector_index_test"
    )
    index_module.load_index()

    retrieval_module = RetrievalOptimizationModule(
        index_module._vectorstore,
        chunks
    )

    return retrieval_module


def test_hybrid_search(setup_modules):
    results = setup_modules.hybrid_search("可乐鸡翅怎么做", top_k=3)
    assert len(results) > 0


def test_metadata_filtered_search(setup_modules):
    filters = {"category": "荤菜"}
    results = setup_modules.metadata_filtered_search("鸡翅", filters, top_k=3)
    assert all(r.metadata.get("category") == "荤菜" for r in results)
```

Run: `pytest tests/test_retrieval_optimization.py -v`

- [ ] **Step 3: Commit**

```bash
git add rag_modules/retrieval_optimization.py tests/test_retrieval_optimization.py
git commit -m "feat: implement retrieval optimization with hybrid search and RRF"
```

---

## Task 5: 生成集成模块

**Files:**
- Create: `rag_modules/generation_integration.py`

- [ ] **Step 1: Create generation_integration.py**

```python
"""生成集成模块 - LLM调用、查询路由、查询重写、答案生成"""
import os
from typing import Iterator, Optional

from langchain_openai import ChatOpenAI


class GenerationIntegrationModule:
    """生成集成模块"""

    def __init__(
        self,
        model_name: str = "glm-4.7-flash-free",
        temperature: float = 0.1,
        max_tokens: int = 2048
    ):
        """初始化生成集成模块

        Args:
            model_name: LLM模型名称
            temperature: 生成温度
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm: Optional[ChatOpenAI] = None

    def setup_llm(self) -> None:
        """初始化LLM（从环境变量读取API密钥）"""
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY environment variable not set")

        base_url = os.getenv("LLM_BASE_URL", "https://open.big.cn/v1")

        self._llm = ChatOpenAI(
            model=self.model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def query_router(self, query: str) -> str:
        """查询类型分类

        Args:
            query: 用户查询

        Returns:
            查询类型: 'list', 'detail' 或 'general'
        """
        if self._llm is None:
            self.setup_llm()

        router_prompt = """根据用户的问题，将其分类为以下三种类型之一：
1. 'list' - 用户想要获取菜品列表或推荐，只需要菜名
   例如：推荐几个素菜、有什么川菜、给我3个简单的菜
2. 'detail' - 用户想要具体的制作方法或详细信息
   例如：宫保鸡丁怎么做、制作步骤、需要什么食材
3. 'general' - 其他一般性问题
   例如：什么是川菜、制作技巧、营养价值

请只返回分类结果：list、detail 或 general

用户问题: """ + query

        response = self._llm.invoke(router_prompt)
        return response.content.strip().lower()

    def query_rewrite(self, query: str) -> str:
        """智能查询重写

        Args:
            query: 用户查询

        Returns:
            重写后的查询
        """
        if self._llm is None:
            self.setup_llm()

        rewrite_prompt = f"""你是一个智能查询分析助手。请分析用户的查询，判断是否需要重写以提高食谱搜索效果。

原始查询: {query}

分析规则：
1. 具体明确的查询（直接返回原查询）：
   - 包含具体菜品名称：如"宫保鸡丁怎么做"
   - 明确的制作询问：如"蛋炒饭需要什么食材"
   - 具体的烹饪技巧：如"如何炒菜不粘锅"

2. 模糊不清的查询（需要重写）：
   - 过于宽泛：如"做菜"、"有什么好吃的"
   - 缺乏具体信息：如"川菜"、"素菜"
   - 口语化表达：如"想吃点什么"

重写原则：
- 保持原意不变
- 增加相关烹饪术语
- 优先推荐简单易做的
- 保持简洁性

请输出最终查询（如果不需要重写就返回原查询）"""

        response = self._llm.invoke(rewrite_prompt)
        return response.content.strip()

    def _build_context(self, docs: list) -> str:
        """构建上下文"""
        context_parts = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"--- 食谱{i} ---")
            context_parts.append(doc.page_content)
        return "\n\n".join(context_parts)

    def generate_basic_answer(self, query: str, docs: list) -> str:
        """生成基础回答

        Args:
            query: 查询
            docs: 相关文档

        Returns:
            回答文本
        """
        if self._llm is None:
            self.setup_llm()

        context = self._build_context(docs)
        prompt = f"""基于以下食谱信息回答用户的问题。

用户问题: {query}

相关食谱信息:
{context}

请给出简洁、准确的回答。"""

        response = self._llm.invoke(prompt)
        return response.content

    def generate_step_by_step_answer(self, query: str, docs: list) -> str:
        """生成分步骤详细回答

        Args:
            query: 查询
            docs: 相关文档

        Returns:
            回答文本
        """
        if self._llm is None:
            self.setup_llm()

        context = self._build_context(docs)
        prompt = f"""你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细的分步骤指导。

用户问题: {query}

相关食谱信息:
{context}

请灵活组织回答，建议包含以下部分（可根据实际内容调整）：

## 菜品介绍
[简要介绍菜品特点和难度]

## 所需食材
[列出主要食材和用量]

## 制作步骤
[详细的分步骤说明，每步包含具体操作和大概所需时间]

## 制作技巧
[仅在有实用技巧时包含。如果没有额外的技巧要分享，可以省略此部分]

注意：
- 根据实际内容灵活调整结构
- 不要强行填充无关内容或重复制作步骤中的信息
- 重点突出实用性和可操作性"""

        response = self._llm.invoke(prompt)
        return response.content

    def generate_list_answer(self, query: str, docs: list) -> str:
        """生成列表式回答

        Args:
            query: 查询
            docs: 相关文档

        Returns:
            回答文本
        """
        if self._llm is None:
            self.setup_llm()

        context = self._build_context(docs)
        prompt = f"""用户想要获取菜品列表或推荐。请根据以下食谱信息，列出推荐的菜品。

用户问题: {query}

相关食谱信息:
{context}

请简洁地列出菜品名称，每个菜品一行。"""

        response = self._llm.invoke(prompt)
        return response.content

    def generate_basic_answer_stream(self, query: str, docs: list) -> Iterator[str]:
        """流式基础回答

        Args:
            query: 查询
            docs: 相关文档

        Yields:
            回答文本块
        """
        if self._llm is None:
            self.setup_llm()

        context = self._build_context(docs)
        prompt = f"""基于以下食谱信息回答用户的问题。

用户问题: {query}

相关食谱信息:
{context}

请给出简洁、准确的回答。"""

        for chunk in self._llm.stream(prompt):
            yield chunk.content

    def generate_step_by_step_answer_stream(self, query: str, docs: list) -> Iterator[str]:
        """流式分步骤回答

        Args:
            query: 查询
            docs: 相关文档

        Yields:
            回答文本块
        """
        if self._llm is None:
            self.setup_llm()

        context = self._build_context(docs)
        prompt = f"""你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细的分步骤指导。

用户问题: {query}

相关食谱信息:
{context}

请灵活组织回答，建议包含以下部分（可根据实际内容调整）：

## 菜品介绍
[简要介绍菜品特点和难度]

## 所需食材
[列出主要食材和用量]

## 制作步骤
[详细的分步骤说明，每步包含具体操作和大概所需时间]

## 制作技巧
[仅在有实用技巧时包含。如果没有额外的技巧要分享，可以省略此部分]

注意：
- 根据实际内容灵活调整结构
- 不要强行填充无关内容或重复制作步骤中的信息
- 重点突出实用性和可操作性"""

        for chunk in self._llm.stream(prompt):
            yield chunk.content
```

- [ ] **Step 2: Test generation module (requires API key)**

Create test file `tests/test_generation_integration.py`:

```python
"""测试生成集成模块"""
import pytest
import os
from rag_modules.generation_integration import GenerationIntegrationModule


@pytest.fixture
def generation_module():
    return GenerationIntegrationModule(
        model_name="glm-4.7-flash-free",
        temperature=0.1,
        max_tokens=2048
    )


@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="Requires API key")
def test_query_router(generation_module):
    result = generation_module.query_router("可乐鸡翅怎么做")
    assert result in ["list", "detail", "general"]


@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="Requires API key")
def test_query_rewrite(generation_module):
    result = generation_module.query_rewrite("川菜")
    assert isinstance(result, str)
    assert len(result) > 0
```

Run: `pytest tests/test_generation_integration.py -v -k "not skip"`

- [ ] **Step 3: Commit**

```bash
git add rag_modules/generation_integration.py tests/test_generation_integration.py
git commit -m "feat: implement generation integration module with query routing"
```

---

## Task 6: 主程序入口

**Files:**
- Create: `main.py`

- [ ] **Step 1: Create main.py**

```python
"""智能菜谱问答助手 - 主程序入口"""
import os
from pathlib import Path
from typing import Iterator, Union

from config import RAGConfig, DEFAULT_CONFIG
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
)


class RecipeRAGSystem:
    """智能菜谱问答系统"""

    def __init__(self, config: RAGConfig = DEFAULT_CONFIG):
        """初始化系统

        Args:
            config: RAG系统配置
        """
        self.config = config
        self.data_module: DataPreparationModule = None
        self.index_module: IndexConstructionModule = None
        self.retrieval_module: RetrievalOptimizationModule = None
        self.generation_module: GenerationIntegrationModule = None

        self._check_environment()

    def _check_environment(self) -> None:
        """检查环境"""
        # 检查数据路径
        data_path = Path(self.config.data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path not found: {self.config.data_path}")

        # 检查API密钥
        if not os.getenv("DEEPSEEK_API_KEY"):
            print("Warning: DEEPSEEK_API_KEY not set. LLM calls will fail.")

    def initialize_system(self) -> None:
        """初始化所有模块"""
        # 1. 初始化数据准备模块
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. 初始化索引构建模块
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )

        # 3. 初始化生成集成模块
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

    def build_knowledge_base(self) -> None:
        """构建知识库（加载或构建索引）"""
        # 1. 尝试加载已保存的索引
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("Loaded existing index.")
            # 加载已保存的索引，仍需要加载文档和分块用于检索
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
        else:
            print("Building new index...")
            # 构建新索引
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            print(f"Loaded {len(self.data_module._documents)} documents, chunked into {len(chunks)} pieces.")

            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()
            print(f"Index built and saved to {self.config.index_save_path}")

        # 初始化检索优化模块
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 打印统计信息
        stats = self.data_module.get_statistics()
        print(f"Statistics: {stats}")

    def _extract_filters_from_query(self, query: str) -> dict:
        """从用户问题中提取元数据过滤条件"""
        filters = {}

        # 分类关键词
        category_keywords = self.data_module.get_supported_categories()
        for cat in category_keywords:
            if cat in query:
                filters['category'] = cat
                break

        # 难度关键词
        difficulty_keywords = self.data_module.get_supported_difficulties()
        for diff in sorted(difficulty_keywords, key=len, reverse=True):
            if diff in query:
                filters['difficulty'] = diff
                break

        return filters

    def ask_question(
        self,
        question: str,
        stream: bool = False
    ) -> Union[str, Iterator[str]]:
        """处理用户问答

        Args:
            question: 用户问题
            stream: 是否使用流式输出

        Returns:
            回答文本或迭代器
        """
        # 1. 查询路由
        route_type = self.generation_module.query_router(question)

        # 2. 根据路由类型决定是否重写查询
        if route_type == 'list':
            rewritten_query = question
        else:
            rewritten_query = self.generation_module.query_rewrite(question)

        # 3. 检索相关文档（支持元数据过滤）
        filters = self._extract_filters_from_query(question)
        if filters:
            relevant_chunks = self.retrieval_module.metadata_filtered_search(
                rewritten_query, filters, top_k=self.config.top_k
            )
        else:
            relevant_chunks = self.retrieval_module.hybrid_search(
                rewritten_query, top_k=self.config.top_k
            )

        # 4. 获取父文档
        relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

        # 5. 根据路由类型生成回答
        if route_type == 'list':
            return self.generation_module.generate_list_answer(question, relevant_docs)
        elif route_type == 'detail':
            if stream:
                return self.generation_module.generate_step_by_step_answer_stream(
                    question, relevant_docs
                )
            else:
                return self.generation_module.generate_step_by_step_answer(
                    question, relevant_docs
                )
        else:
            if stream:
                return self.generation_module.generate_basic_answer_stream(
                    question, relevant_docs
                )
            else:
                return self.generation_module.generate_basic_answer(
                    question, relevant_docs
                )

    def run_interactive(self) -> None:
        """运行交互式问答"""
        print("=" * 60)
        print("  智能菜谱问答系统  ")
        print("=" * 60)

        # 初始化
        self.initialize_system()

        # 构建知识库
        self.build_knowledge_base()

        print("\n交互式问答 (输入'退出'结束):")

        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break

                # 询问是否使用流式输出
                stream_choice = input("是否使用流式输出? (y/n, 默认y): ").strip().lower()
                use_stream = stream_choice != 'n'

                print("\n回答:")
                if use_stream:
                    for chunk in self.ask_question(user_input, stream=True):
                        print(chunk, end="", flush=True)
                    print("\n")
                else:
                    answer = self.ask_question(user_input, stream=False)
                    print(f"{answer}\n")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")

        print("\n感谢使用智能菜谱问答系统！")


def main():
    """主函数"""
    # 加载环境变量
    from dotenv import load_dotenv
    load_dotenv()

    # 创建并运行系统
    system = RecipeRAGSystem(DEFAULT_CONFIG)
    system.run_interactive()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test main module structure**

Run: `python -c "from main import RecipeRAGSystem; print('Main module OK')"`

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: implement main entry point with interactive Q&A"
```

---

## Task 7: 环境变量文件和测试

**Files:**
- Create: `.env.example`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create .env.example**

```bash
# LLM API配置
DEEPSEEK_API_KEY=your_api_key_here
LLM_BASE_URL=https://open.big.cn/v1
```

- [ ] **Step 2: Create tests/__init__.py**

```python
"""测试包"""
```

- [ ] **Step 3: Verify all imports work**

Run: `python -c "from rag_modules import DataPreparationModule, IndexConstructionModule, RetrievalOptimizationModule, GenerationIntegrationModule; from main import RecipeRAGSystem; print('All imports OK')"`

- [ ] **Step 4: Commit**

```bash
git add .env.example tests/__init__.py
git commit -m "chore: add env example and test init"
```

---

## Task 8: 功能验收测试

- [ ] **Step 1: Test F1 - System startup**

Run: `python main.py` (will fail without API key, but tests initialization)

Expected: System initializes and enters interactive mode (or exits gracefully)

- [ ] **Step 2: Verify index files are created**

Run: `ls -la vector_index/`

Expected: index.faiss and index.pkl exist

- [ ] **Step 3: Verify requirements installation**

Run: `pip install -r requirements.txt --dry-run`

Expected: No conflicts

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "feat: complete recipe RAG system implementation"
```

---

## 依赖关系

```
Task 1 (Config) --> Task 2 (Data Prep) --> Task 3 (Index) --> Task 4 (Retrieval) --> Task 5 (Generation) --> Task 6 (Main) --> Task 7 (Tests) --> Task 8 (Validation)
```

---

## 注意事项

1. **API Key**: 需要设置 `DEEPSEEK_API_KEY` 环境变量才能使用LLM功能
2. **首次运行**: 首次运行会构建向量索引，可能需要1-2分钟
3. **测试**: 在有API key的情况下运行完整测试
