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

        base_url = os.getenv("LLM_BASE_URL", "https://api.minimax.chat/v1")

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
