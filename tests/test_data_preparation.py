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