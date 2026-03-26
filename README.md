# WhatToEat

一个基于 RAG（检索增强生成）技术的智能菜谱问答助手，能够根据用户的口味偏好和食材情况，智能推荐并详细介绍各类菜品的制作方法。

## 功能特性

- **智能问答**：支持用户以自然语言提问，如"宫保鸡丁怎么做"、"推荐几个简单的素菜"
- **查询类型识别**：自动识别问题是列表类、详情类还是通用类，匹配最佳回答策略
- **混合检索**：结合向量检索和 BM25 关键词检索，提供精准的菜谱推荐
- **元数据过滤**：支持按分类（荤菜、素菜、甜品等）和难度筛选
- **流式输出**：支持流式回复，快速获取回答

## 项目结构

```
WhatToEat/
├── main.py                      # 主程序入口
├── config.py                    # 配置管理
├── requirements.txt             # 依赖列表
├── .env.example                 # 环境变量示例
├── rag_modules/
│   ├── __init__.py
│   ├── data_preparation.py      # 文档加载与分块
│   ├── index_construction.py    # 向量索引构建
│   ├── retrieval_optimization.py # 检索优化
│   └── generation_integration.py # LLM 调用与答案生成
├── data/cook/dishes/            # 菜谱数据
│   ├── aquatic/                 # 水产类
│   ├── breakfast/               # 早餐类
│   ├── condiment/              # 调料类
│   ├── dessert/                 # 甜品类
│   ├── drink/                   # 饮品
│   ├── meat_dish/               # 荤菜类
│   ├── soup/                    # 汤品类
│   ├── staple/                  # 主食类
│   └── vegetable_dish/          # 素菜类
└── vector_index/                # 向量索引存储（运行时生成）
```

## 快速开始

### 环境要求

- Python 3.9+
- 依赖包：见 `requirements.txt`

### 安装步骤

1. **克隆项目**
   ```bash
   git clone https://github.com/starlikerains/WhatToEat.git
   cd WhatToEat
   ```

2. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

3. **配置 API Key**

   复制环境变量示例文件：
   ```bash
   cp .env.example .env
   ```

   编辑 `.env` 文件，填入你的 API Key：
   ```
   DEEPSEEK_API_KEY=your_api_key_here
   LLM_BASE_URL=https://api.minimax.chat/v1
   ```

   支持的 LLM：MiniMax、DeepSeek 等兼容 OpenAI API 格式的大模型

4. **运行程序**
   ```bash
   python main.py
   ```

### 使用示例

```
============================================================
  智能菜谱问答系统
============================================================
Loaded existing index.
Statistics: {'total_docs': 300, 'total_chunks': 1500, 'categories': {...}}

交互式问答 (输入'退出'结束):

您的问题: 宫保鸡丁怎么做

回答:
## 菜品介绍
宫保鸡丁是一道经典川菜，以鸡胸肉为主料，花生米、干辣椒等为辅料...

## 所需食材
- 鸡胸肉 300g
- 花生米 50g
- 干辣椒 10g
...

是否使用流式输出? (y/n, 默认y): y
...
```

## 技术架构

- **嵌入模型**：BAAI/bge-small-zh-v1.5
- **向量数据库**：FAISS
- **LLM**：MiniMax-M2.7（支持 OpenAI 兼容 API）
- **框架**：LangChain

## License

MIT License
