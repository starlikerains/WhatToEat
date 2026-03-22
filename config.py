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