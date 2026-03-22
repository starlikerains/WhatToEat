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
