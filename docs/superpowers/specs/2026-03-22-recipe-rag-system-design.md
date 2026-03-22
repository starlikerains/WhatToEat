# 智能菜谱问答助手 - 需求文档

> 本文档用于指导AI从零生成一个完整的RAG菜谱问答系统项目。
> 文档中包含完整的架构设计、模块规格、数据格式、接口定义和示例数据。

---

## 一、项目概述

### 1.1 项目背景

本项目是一个基于RAG（检索增强生成）技术的智能菜谱问答助手，旨在帮助用户解决"今天吃什么"的世纪难题。用户可以通过自然语言询问菜品的制作方法、寻求菜品推荐、查询食材信息等。

### 1.2 项目目标

- 构建一个可运行的RAG系统，实现菜谱智能问答
- 支持多种查询类型（列表推荐、详细步骤、一般问题）
- 提供流式输出能力，提升用户体验
- 实现索引缓存，避免重复构建

### 1.3 技术选型理由

| 组件 | 选择 | 理由 |
|------|------|------|
| 向量数据库 | FAISS | 轻量级、易部署、适合中小规模数据 |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 | 中文支持好、推理速度快、效果适中 |
| LLM接口 | ChatOpenAI兼容接口 | 支持多种LLM provider，配置灵活 |
| 文本分割 | MarkdownHeaderTextSplitter | 保留菜谱结构化信息 |
| 检索策略 | 向量+BM25混合检索 | 平衡语义理解和关键词匹配 |

### 1.4 项目约束

- 数据源：Markdown格式的菜谱文件
- 环境：Python 3.12+
- 依赖管理：requirements.txt
- API要求：支持OpenAI兼容的LLM API接口

---

## 二、项目结构

### 2.1 目录结构

```
project_root/
├── config.py                      # 配置管理模块
├── main.py                        # 主程序入口
├── requirements.txt                # 依赖列表
├── rag_modules/                    # 核心RAG模块
│   ├── __init__.py
│   ├── data_preparation.py         # 数据准备模块
│   ├── index_construction.py       # 索引构建模块
│   ├── retrieval_optimization.py   # 检索优化模块
│   └── generation_integration.py   # 生成集成模块
└── vector_index/                    # 向量索引缓存目录（运行时自动创建）
```

### 2.2 模块职责

| 模块 | 职责 |
|------|------|
| config.py | 统一管理系统配置（路径、模型参数、API配置） |
| main.py | 主程序入口，调度各模块完成问答流程 |
| data_preparation.py | 文档加载、元数据增强、Markdown结构分块 |
| index_construction.py | 向量嵌入、FAISS索引构建与持久化 |
| retrieval_optimization.py | 混合检索、RRF重排、元数据过滤 |
| generation_integration.py | LLM调用、查询路由、查询重写、答案生成 |

---

## 三、数据格式规范

### 3.1 菜谱Markdown格式

菜谱文件必须遵循以下Markdown结构：

```markdown
# {菜品名称}的做法

预估烹饪难度：★☆☆☆☆ / ★★☆☆☆ / ★★★☆☆ / ★★★★☆ / ★★★★★

## 必备原料和工具
* 原料1
* 原料2
...

## 计算
按照 N 盘的份量：
* 原料1 = X克
* 原料2 = Y毫升
...

## 操作
* 步骤1
* 步骤2
...

## 附加内容
* 技巧提示1
* 技巧提示2
...
```

### 3.2 分类标签定义

系统支持的菜品分类（必须与文件夹名称对应）：

| 分类键 | 分类标签 | 对应文件夹 |
|--------|----------|------------|
| meat_dish | 荤菜 | meat_dish/ |
| vegetable_dish | 素菜 | vegetable_dish/ |
| soup | 汤品 | soup/ |
| dessert | 甜品 | dessert/ |
| breakfast | 早餐 | breakfast/ |
| staple | 主食 | staple/ |
| aquatic | 水产 | aquatic/ |
| condiment | 调料 | condiment/ |
| drink | 饮品 | drink/ |

### 3.3 难度等级定义

| 难度标记 | 难度标签 |
|----------|----------|
| ★ | 非常简单 |
| ★★ | 简单 |
| ★★★ | 中等 |
| ★★★★ | 困难 |
| ★★★★★ | 非常困难 |

### 3.4 元数据结构

每个菜谱文档的元数据：

| 字段 | 来源 | 说明 |
|------|------|------|
| source | 文件路径 | 原始文件路径 |
| parent_id | MD5哈希 | 父文档唯一标识 |
| doc_type | 固定值 | "parent" 或 "child" |
| category | 文件路径解析 | 菜品分类 |
| dish_name | 文件名 | 菜品名称（不含.md） |
| difficulty | 内容解析 | 难度等级 |
| chunk_id | UUID | 子块唯一标识（仅子文档） |
| chunk_index | 分割顺序 | 子块在父文档中的位置（仅子文档） |

---

## 四、模块详细规格

### 4.1 配置模块 (config.py)

#### 配置类 RAGConfig

```python
@dataclass
class RAGConfig:
    # 路径配置
    data_path: str              # 菜谱数据文件夹路径
    index_save_path: str        # 向量索引保存路径

    # 模型配置
    embedding_model: str        # 嵌入模型名称
    llm_model: str              # LLM模型名称

    # 检索配置
    top_k: int                  # 检索返回数量

    # 生成配置
    temperature: float          # 生成温度
    max_tokens: int             # 最大token数
```

#### 默认配置值

```python
DEFAULT_CONFIG = RAGConfig(
    data_path="data/cook",           # 相对于项目的菜谱数据路径
    index_save_path="./vector_index", # 向量索引缓存路径
    embedding_model="BAAI/bge-small-zh-v1.5",
    llm_model="glm-4.7-flash-free",
    top_k=3,
    temperature=0.1,
    max_tokens=2048
)
```

#### 配置接口要求

- `from_dict(cls, config_dict) -> RAGConfig`: 从字典创建配置
- `to_dict(self) -> Dict[str, Any]`: 转换为字典

---

### 4.2 数据准备模块 (data_preparation.py)

#### 类 DataPreparationModule

**初始化参数：**
- `data_path: str` - 菜谱文件夹路径

**核心方法：**

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| load_documents() | 无 | List[Document] | 加载所有Markdown菜谱文件 |
| chunk_documents() | 无 | List[Document] | 按Markdown标题结构分块 |
| get_parent_documents(child_chunks) | 子块列表 | List[Document] | 根据子块获取父文档（去重） |
| get_statistics() | 无 | Dict[str, Any] | 获取数据统计信息 |
| filter_documents_by_category(category) | 分类名称 | List[Document] | 按分类过滤文档 |
| filter_documents_by_difficulty(difficulty) | 难度等级 | List[Document] | 按难度过滤文档 |

**分类和难度常量：**

```python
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
CATEGORY_LABELS = ['荤菜', '素菜', '汤品', '甜品', '早餐', '主食', '水产', '调料', '饮品']
DIFFICULTY_LABELS = ['非常简单', '简单', '中等', '困难', '非常困难']
```

**分块策略：**
- 使用 `MarkdownHeaderTextSplitter` 按标题层级分割
- 分割层级：#（一级）、##（二级）、###（三级）
- 保留标题内容，不去除
- 父子关系映射：子块通过 `parent_id` 关联父文档

---

### 4.3 索引构建模块 (index_construction.py)

#### 类 IndexConstructionModule

**初始化参数：**
- `model_name: str` - 嵌入模型名称，默认 "BAAI/bge-small-zh-v1.5"
- `index_save_path: str` - 索引保存路径，默认 "./vector_index"

**核心方法：**

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| setup_embeddings() | 无 | None | 初始化嵌入模型 |
| build_vector_index(chunks) | 文档块列表 | FAISS | 构建向量索引 |
| save_index() | 无 | None | 保存索引到磁盘 |
| load_index() | 无 | FAISS 或 None | 从磁盘加载索引 |
| add_documents(new_chunks) | 新文档块 | None | 向现有索引添加文档 |
| similarity_search(query, k) | 查询文本, k | List[Document] | 相似度搜索 |

**索引持久化：**
- 保存格式：FAISS本地格式（index.faiss + index.pkl）
- 加载时需设置 `allow_dangerous_deserialization=True`

---

### 4.4 检索优化模块 (retrieval_optimization.py)

#### 类 RetrievalOptimizationModule

**初始化参数：**
- `vectorstore: FAISS` - FAISS向量存储对象
- `chunks: List[Document]` - 文档块列表

**核心方法：**

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| setup_retrievers() | 无 | None | 初始化向量检索器和BM25检索器 |
| hybrid_search(query, top_k) | 查询, top_k | List[Document] | 混合检索（向量+BM25+RRF） |
| metadata_filtered_search(query, filters, top_k) | 查询, 过滤器, top_k | List[Document] | 元数据过滤检索 |

**混合检索算法：**

1. 向量检索：使用 `vectorstore.as_retriever(search_type="similarity")`
2. BM25检索：使用 `BM25Retriever.from_documents(chunks, k=5)`
3. RRF重排：使用 Reciprocal Rank Fusion 算法融合两种检索结果

**RRF公式：**
```
score(doc) = Σ 1 / (k + rank(doc))
```
其中 k=60（平滑参数）

**元数据过滤器格式：**
```python
filters = {
    "category": "荤菜",      # 或 "category": ["荤菜", "水产"]
    "difficulty": "简单"
}
```

---

### 4.5 生成集成模块 (generation_integration.py)

#### 类 GenerationIntegrationModule

**初始化参数：**
- `model_name: str` - LLM模型名称
- `temperature: float` - 生成温度，默认 0.1
- `max_tokens: int` - 最大token数，默认 2048

**核心方法：**

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| setup_llm() | 无 | None | 初始化LLM（从环境变量读取API密钥） |
| query_router(query) | 用户查询 | str | 查询类型分类 |
| query_rewrite(query) | 用户查询 | str | 智能查询重写 |
| generate_basic_answer(query, docs) | 查询, 文档 | str | 生成基础回答 |
| generate_step_by_step_answer(query, docs) | 查询, 文档 | str | 生成分步骤详细回答 |
| generate_list_answer(query, docs) | 查询, 文档 | str | 生成列表式回答 |
| generate_basic_answer_stream(query, docs) | 查询, 文档 | Iterator[str] | 流式基础回答 |
| generate_step_by_step_answer_stream(query, docs) | 查询, 文档 | Iterator[str] | 流式分步骤回答 |

**查询路由类型：**

| 类型 | 判断条件 | 回答策略 |
|------|----------|----------|
| list | 用户想要获取菜品列表或推荐 | generate_list_answer：简洁输出菜名列表 |
| detail | 用户想要具体的制作方法或详细信息 | generate_step_by_step_answer：分步骤详细指导 |
| general | 其他一般性问题 | generate_basic_answer：基础回答模式 |

**查询路由Prompt：**
```
根据用户的问题，将其分类为以下三种类型之一：
1. 'list' - 用户想要获取菜品列表或推荐，只需要菜名
   例如：推荐几个素菜、有什么川菜、给我3个简单的菜
2. 'detail' - 用户想要具体的制作方法或详细信息
   例如：宫保鸡丁怎么做、制作步骤、需要什么食材
3. 'general' - 其他一般性问题
   例如：什么是川菜、制作技巧、营养价值

请只返回分类结果：list、detail 或 general
```

**查询重写Prompt：**
```
你是一个智能查询分析助手。请分析用户的查询，判断是否需要重写以提高食谱搜索效果。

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

请输出最终查询（如果不需要重写就返回原查询）
```

**分步骤回答Prompt模板：**
```
你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细的分步骤指导。

用户问题: {question}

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
- 重点突出实用性和可操作性
```

**API接口要求：**
- 必须从环境变量读取API密钥（`DEEPSEEK_API_KEY` 或类似）
- 支持自定义base_url配置
- 使用OpenAI兼容的Chat接口

---

## 五、主程序规格 (main.py)

### 5.1 主类 RecipeRAGSystem

**初始化参数：**
- `config: RAGConfig` - RAG系统配置

**核心方法：**

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| __init__(config) | RAGConfig | None | 初始化系统，检查数据路径和API密钥 |
| initialize_system() | 无 | None | 初始化所有模块 |
| build_knowledge_base() | 无 | None | 构建知识库（加载或构建索引） |
| ask_question(question, stream) | 问题, 是否流式 | str 或 Iterator | 处理用户问答 |
| run_interactive() | 无 | None | 运行交互式问答模式 |

**系统初始化流程：**

```python
def initialize_system(self):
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
```

**知识库构建流程：**

```python
def build_knowledge_base(self):
    # 1. 尝试加载已保存的索引
    vectorstore = self.index_module.load_index()

    if vectorstore is not None:
        # 加载已保存的索引
        # 仍需要加载文档和分块用于检索
        self.data_module.load_documents()
        chunks = self.data_module.chunk_documents()
    else:
        # 构建新索引
        self.data_module.load_documents()
        chunks = self.data_module.chunk_documents()
        vectorstore = self.index_module.build_vector_index(chunks)
        self.index_module.save_index()

    # 初始化检索优化模块
    self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)
```

**问答流程：**

```python
def ask_question(self, question, stream=False):
    # 1. 查询路由
    route_type = self.generation_module.query_router(question)

    # 2. 根据路由类型决定是否重写查询
    if route_type == 'list':
        rewritten_query = question  # 列表查询保持原样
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
```

### 5.2 交互式问答

```python
def run_interactive(self):
    """运行交互式问答"""
    print("=" * 60)
    print("🍽️  智能菜谱问答系统  🍽️")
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
```

### 5.3 元数据过滤器提取

```python
def _extract_filters_from_query(self, query):
    """从用户问题中提取元数据过滤条件"""
    filters = {}

    # 分类关键词
    category_keywords = DataPreparationModule.get_supported_categories()
    for cat in category_keywords:
        if cat in query:
            filters['category'] = cat
            break

    # 难度关键词
    difficulty_keywords = DataPreparationModule.get_supported_difficulties()
    for diff in sorted(difficulty_keywords, key=len, reverse=True):
        if diff in query:
            filters['difficulty'] = diff
            break

    return filters
```

---

## 六、依赖清单 (requirements.txt)

```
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

---

## 七、环境变量要求

系统需要以下环境变量：

| 变量名 | 说明 | 示例 |
|--------|------|------|
| DEEPSEEK_API_KEY | LLM API密钥 | sk-xxxxxx |
| HF_ENDPOINT | HuggingFace镜像（可选） | https://hf-mirror.com |

---

## 八、示例数据

### 8.1 示例菜谱文件

**文件路径：** `data/cook/dishes/meat_dish/可乐鸡翅.md`

**文件内容：**
```markdown
# 可乐鸡翅的做法

预估烹饪难度：★★★

## 必备原料和工具

* 鸡翅中
* 可乐
* 白糖
* 生抽
* 盐
* 生姜
* 料酒或啤酒
* 小葱

## 计算

按照 1 盘的份量：

* 鸡翅 10 ～ 12 只
* 可乐 500ml
* 白糖 10 克
* 生抽 15 克
* 老抽 3 克
* 盐 2 克
* 生姜 2 片
* 料酒 20 毫升
* 小葱挽成结

## 操作

* 鸡翅入锅，倒入冷水淹没。放生姜 1 片和料酒 10 ～ 20 毫升。大火煮开（ 大约 2 分钟 ）后，撇去浮沫，沥出水分
* 捞出鸡翅，可用刀将两边各划上两口改刀。生抽约 10 克腌制鸡翅 10 分钟
* 锅重新小火起油，先将剩余姜片爆香，然后下入腌好的鸡翅。将鸡翅煎至金黄翻面
* 鸡翅金黄，倒入可乐没过鸡翅，开大火将锅中可乐煮沸，然后撇去漂浮的黑色浮沫
* 调味：加入食用盐 2 克，白糖 10 克，生抽 3 克调味
* 等到葱结变黄，和姜片一起捞出，转中火继续慢煮可乐鸡翅
* 等到可乐呈现挂丝状态，关小火让汁牢牢挂在鸡翅上。出锅，装盘。

## 附加内容

* 加入生姜爆香的同时能防止鸡翅粘锅
* 最后收汁时勿开过大火，防止味道偏苦
* 本菜品偏甜
```

### 8.2 数据目录结构

```
data/cook/
└── dishes/
    ├── meat_dish/         # 荤菜
    │   └── 可乐鸡翅.md
    ├── vegetable_dish/    # 素菜
    ├── soup/              # 汤品
    ├── dessert/           # 甜品
    ├── breakfast/         # 早餐
    ├── staple/           # 主食
    ├── aquatic/          # 水产
    ├── condiment/         # 调料
    └── drink/            # 饮品
```

---

## 九、验收标准

### 9.1 功能验收

| 编号 | 测试用例 | 预期结果 |
|------|----------|----------|
| F1 | 运行 `python main.py` | 系统正常启动，进入交互模式 |
| F2 | 输入 "可乐鸡翅怎么做" | 返回详细的分步骤制作方法 |
| F3 | 输入 "推荐几个素菜" | 返回素菜列表 |
| F4 | 输入 "给我3个简单的菜" | 返回3个简单难度的菜名 |
| F5 | 输入 "川菜" | 系统识别为模糊查询，进行重写后检索 |
| F6 | 首次运行后再次运行 | 加载缓存的向量索引，秒级启动 |
| F7 | 输入 "退出" | 退出交互模式 |

### 9.2 技术验收

| 编号 | 检查项 | 验收条件 |
|------|--------|----------|
| T1 | 依赖安装 | `pip install -r requirements.txt` 无报错 |
| T2 | 索引构建 | vector_index/ 目录下生成 index.faiss 和 index.pkl |
| T3 | 环境变量 | 设置 DEEPSEEK_API_KEY 后系统正常调用LLM |
| T4 | 模块导入 | 所有 `from rag_modules import ...` 可正常执行 |
| T5 | 类型标注 | 核心方法包含类型标注 |

### 9.3 回答质量验收

| 编号 | 检查项 | 验收条件 |
|------|--------|----------|
| Q1 | 回答完整性 | 详细查询返回包含：菜品介绍、食材、步骤、技巧 |
| Q2 | 回答准确性 | 食材用量和步骤顺序与原文一致 |
| Q3 | 流式输出 | 流式输出首字延迟 < 1秒 |
| Q4 | 列表格式 | 列表查询返回简洁的菜品名称列表 |

---

## 十、注意事项

1. **API配置**：首次使用需配置LLM API密钥
2. **首次运行**：首次运行会构建向量索引，约需1-2分钟
3. **数据格式**：菜谱文件必须严格遵循Markdown格式
4. **分类识别**：分类由文件夹名称自动识别，文件必须放在正确分类目录下
5. **难度识别**：难度由文档中的 ★ 数量自动识别

---

## 附录：完整执行流程图

```
┌─────────────────────────────────────────────────────────────┐
│                        系统启动                               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. 初始化系统                                                │
│    - 检查数据路径                                             │
│    - 检查API密钥                                              │
│    - 初始化各模块                                             │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. 构建知识库                                                │
│    ┌─────────────────────────────────────────────┐           │
│    │ 索引存在? ───Yes──> 加载索引                  │           │
│    └─────────────────────────────────────────────┘           │
│    ┌─────────────────────────────────────────────┐           │
│    │ No ──> 加载文档 --> 分块 --> 构建索引 --> 保存 │           │
│    └─────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. 交互问答                                                  │
│    输入问题 --> 查询路由 --> 查询重写（可选）                  │
│         │                                                   │
│         ▼                                                   │
│    ┌─────────────────────────────────────────────┐           │
│    │ 检索：混合检索 + RRF重排 + 元数据过滤         │           │
│    └─────────────────────────────────────────────┘           │
│         │                                                   │
│         ▼                                                   │
│    获取父文档 --> 根据路由类型生成回答 --> 输出                │
└─────────────────────────────────────────────────────────────┘
```
