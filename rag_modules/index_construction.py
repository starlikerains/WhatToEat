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
