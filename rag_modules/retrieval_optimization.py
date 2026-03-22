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
