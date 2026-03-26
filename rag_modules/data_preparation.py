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
                # 使用确定性ID，基于parent_id和chunk_index
                chunk_id = hashlib.md5(
                    f"{doc.metadata['parent_id']}_{idx}".encode()
                ).hexdigest()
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