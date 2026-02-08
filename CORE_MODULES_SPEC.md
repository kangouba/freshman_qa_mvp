# 核心模块功能与接口规范

## 1. 问答引擎模块 (QA Engine)

### 1.1 模块概述

问答引擎是系统的核心模块，负责处理用户查询并生成回答。它接收用户的输入，通过向量检索获取相关知识，结合LLM模型生成最终答案，并返回给用户。

### 1.2 类定义

```python
class QAEngine:
    """问答引擎类
    
    负责处理用户查询，结合知识库和LLM模型生成回答。
    """
    
    def __init__(self, llm_config=None, retrieval_config=None):
        """初始化问答引擎
        
        参数:
            llm_config: LLM模型配置
            retrieval_config: 检索配置
        """
        pass
    
    def process_query(self, query, top_k=3, use_llm=True):
        """处理用户查询
        
        参数:
            query: 用户查询字符串
            top_k: 检索结果数量
            use_llm: 是否使用LLM生成回答
        
        返回:
            dict: {"answer": 回答内容, "source": 来源, "confidence": 置信度}
        """
        pass
    
    def generate_prompt(self, query, context):
        """生成LLM提示词
        
        参数:
            query: 用户查询
            context: 相关知识
        
        返回:
            str: 提示词
        """
        pass
    
    def call_llm(self, prompt):
        """调用LLM模型
        
        参数:
            prompt: 提示词
        
        返回:
            str: LLM生成的回答
        """
        pass
    
    def optimize_answer(self, answer, context):
        """优化回答
        
        参数:
            answer: 原始回答
            context: 相关知识
        
        返回:
            str: 优化后的回答
        """
        pass
```

### 1.3 核心功能

#### 1.3.1 查询处理

**功能描述**：接收用户查询，经过预处理后调用向量检索和LLM模型，生成最终回答。

**流程**：
1. 接收用户查询
2. 预处理查询（分词、去停用词等）
3. 调用向量检索获取相关知识
4. 根据配置决定是否使用LLM生成回答
5. 生成最终回答并返回

**输入**：
```python
query = "报到时间是什么时候？"
top_k = 3
use_llm = True
```

**输出**：
```python
{
    "answer": "报到时间为9月1日至9月3日，建议新生提前一天到达",
    "source": "知识库+LLM",
    "confidence": 0.95,
    "context": [
        "报到时间为9月1日至9月3日",
        "新生可以提前一天到达学校",
        "报到地点为学校体育馆"
    ]
}
```

#### 1.3.2 提示词生成

**功能描述**：根据用户查询和相关知识生成适合LLM模型的提示词。

**输入**：
```python
query = "如何申请宿舍？"
context = [
    "新生可以通过学校官网申请宿舍",
    "申请宿舍需要提供身份证号和录取通知书",
    "宿舍申请截止日期为8月20日"
]
```

**输出**：
```python
"""
根据以下关于高校新生入学的规定，回答用户的问题。

规定内容：
新生可以通过学校官网申请宿舍
申请宿舍需要提供身份证号和录取通知书
宿舍申请截止日期为8月20日

用户问题：如何申请宿舍？

请基于上述规定内容，用中文简洁明了地回答用户问题，不要添加任何额外信息。
"""
```

### 1.4 API接口

#### 1.4.1 问答接口

**URL**: `/api/chat`

**方法**: POST

**请求体**:
```json
{
    "query": "报到时间是什么时候？",
    "top_k": 3,
    "use_llm": true
}
```

**响应**:
```json
{
    "answer": "报到时间为9月1日至9月3日",
    "source": "知识库+LLM",
    "confidence": 0.95,
    "context": [
        "报到时间为9月1日至9月3日",
        "新生可以提前一天到达学校"
    ]
}
```

#### 1.4.2 健康检查接口

**URL**: `/api/health`

**方法**: GET

**响应**:
```json
{
    "status": "healthy",
    "modules": {
        "llm": "ready",
        "retrieval": "ready"
    },
    "timestamp": "2023-08-01T12:00:00Z"
}
```

## 2. 知识库管理模块 (Knowledge Base Management)

### 2.1 模块概述

知识库管理模块负责管理系统的语料库和向量索引。它提供了语料的增删改查功能，生成向量嵌入，并建立高效的检索索引。

### 2.2 类定义

```python
class KnowledgeBaseManager:
    """知识库管理类
    
    负责管理语料库和向量索引。
    """
    
    def __init__(self, embedding_model=None, index_path="data/faiss.index"):
        """初始化知识库管理器
        
        参数:
            embedding_model: 嵌入模型
            index_path: 索引文件路径
        """
        pass
    
    def add_corpus(self, texts, metadata=None):
        """添加语料
        
        参数:
            texts: 语料文本列表
            metadata: 元数据列表
        
        返回:
            int: 添加的语料数量
        """
        pass
    
    def delete_corpus(self, ids):
        """删除语料
        
        参数:
            ids: 语料ID列表
        
        返回:
            int: 删除的语料数量
        """
        pass
    
    def update_corpus(self, updates):
        """更新语料
        
        参数:
            updates: 更新列表 [{"id": id, "text": text, "metadata": metadata}]
        
        返回:
            int: 更新的语料数量
        """
        pass
    
    def search(self, query, top_k=3):
        """搜索相关语料
        
        参数:
            query: 查询字符串
            top_k: 返回结果数量
        
        返回:
            list: [{"text": 文本, "score": 相似度, "metadata": 元数据}]
        """
        pass
    
    def build_index(self):
        """构建向量索引
        
        返回:
            bool: 构建是否成功
        """
        pass
    
    def save_index(self, path="data/faiss.index"):
        """保存索引
        
        参数:
            path: 保存路径
        
        返回:
            bool: 保存是否成功
        """
        pass
    
    def load_index(self, path="data/faiss.index"):
        """加载索引
        
        参数:
            path: 索引路径
        
        返回:
            bool: 加载是否成功
        """
        pass
```

### 2.3 核心功能

#### 2.3.1 语料管理

**功能描述**：提供语料的添加、删除、更新和查询功能。

**输入**（添加语料）：
```python
texts = [
    "报到时间为9月1日至9月3日",
    "新生可以通过学校官网申请宿舍"
]
metadata = [
    {"category": "报到", "source": "入学指南"},
    {"category": "宿舍", "source": "后勤服务"}
]
```

**输出**：
```python
2  # 添加的语料数量
```

#### 2.3.2 向量检索

**功能描述**：根据用户查询生成向量，在向量索引中搜索最相似的语料。

**输入**：
```python
query = "报到时间"
top_k = 3
```

**输出**：
```python
[
    {
        "text": "报到时间为9月1日至9月3日",
        "score": 0.98,
        "metadata": {"category": "报到", "source": "入学指南"}
    },
    {
        "text": "新生需要在报到时提交身份证复印件",
        "score": 0.85,
        "metadata": {"category": "报到", "source": "入学指南"}
    },
    {
        "text": "报到地点为学校体育馆",
        "score": 0.80,
        "metadata": {"category": "报到", "source": "入学指南"}
    }
]
```

### 2.4 API接口

#### 2.4.1 添加语料

**URL**: `/api/knowledge/add`

**方法**: POST

**请求体**:
```json
{
    "texts": [
        "报到时间为9月1日至9月3日",
        "新生可以通过学校官网申请宿舍"
    ],
    "metadata": [
        {"category": "报到", "source": "入学指南"},
        {"category": "宿舍", "source": "后勤服务"}
    ]
}
```

**响应**:
```json
{
    "status": "success",
    "added_count": 2,
    "ids": [1, 2]
}
```

#### 2.4.2 删除语料

**URL**: `/api/knowledge/delete`

**方法**: POST

**请求体**:
```json
{
    "ids": [1, 2]
}
```

**响应**:
```json
{
    "status": "success",
    "deleted_count": 2
}
```

#### 2.4.3 更新语料

**URL**: `/api/knowledge/update`

**方法**: POST

**请求体**:
```json
{
    "updates": [
        {
            "id": 1,
            "text": "报到时间为9月2日至9月4日",
            "metadata": {"category": "报到", "source": "入学指南2023"}
        }
    ]
}
```

**响应**:
```json
{
    "status": "success",
    "updated_count": 1
}
```

#### 2.4.4 搜索语料

**URL**: `/api/knowledge/search`

**方法**: POST

**请求体**:
```json
{
    "query": "报到时间",
    "top_k": 3
}
```

**响应**:
```json
{
    "status": "success",
    "results": [
        {
            "id": 1,
            "text": "报到时间为9月1日至9月3日",
            "score": 0.98,
            "metadata": {"category": "报到", "source": "入学指南"}
        }
    ]
}
```

## 3. 模型服务层接口规范

### 3.1 接口概述

模型服务层提供了统一的API接口，用于前端与系统的交互。所有接口均采用RESTful设计风格，使用JSON格式进行数据交换。

### 3.2 接口列表

| 接口名称 | URL | 方法 | 功能描述 |
|---------|-----|------|---------|
| 聊天接口 | /api/chat | POST | 处理用户查询，返回回答 |
| 语音识别接口 | /api/voice/recognize | POST | 将语音转换为文本 |
| 语音合成接口 | /api/voice/synthesize | POST | 将文本转换为语音 |
| 添加语料 | /api/knowledge/add | POST | 添加语料到知识库 |
| 删除语料 | /api/knowledge/delete | POST | 从知识库删除语料 |
| 更新语料 | /api/knowledge/update | POST | 更新知识库中的语料 |
| 搜索语料 | /api/knowledge/search | POST | 在知识库中搜索语料 |
| 模型微调 | /api/model/finetune | POST | 微调LLM模型 |
| 健康检查 | /api/health | GET | 检查系统健康状态 |

### 3.3 请求与响应格式

#### 3.3.1 聊天接口

**请求**:
```json
{
    "query": "报到时间是什么时候？",
    "type": "text",
    "top_k": 3,
    "use_llm": true
}
```

**响应**:
```json
{
    "code": 200,
    "message": "success",
    "data": {
        "answer": "报到时间为9月1日至9月3日",
        "source": "知识库+LLM",
        "confidence": 0.95,
        "context": [
            "报到时间为9月1日至9月3日",
            "新生可以提前一天到达学校"
        ]
    }
}
```

#### 3.3.2 错误响应格式

**响应**:
```json
{
    "code": 400,
    "message": "请求参数错误",
    "error": "query参数不能为空"
}
```

## 4. 答案精准匹配算法

### 4.1 算法概述

答案精准匹配算法结合了向量相似度搜索和传统文本匹配技术，提高了检索结果的准确性。

### 4.2 算法流程

1. **向量相似度搜索**：使用FAISS进行高效的近似最近邻搜索
2. **TF-IDF权重优化**：结合TF-IDF权重调整相似度分数
3. **上下文感知**：考虑上下文信息，优化匹配结果
4. **结果排序**：根据综合相似度对结果进行排序

### 4.3 实现代码

```python
def precise_match(query, corpus, top_k=3):
    """精准匹配算法
    
    参数:
        query: 查询字符串
        corpus: 语料列表
        top_k: 返回结果数量
    
    返回:
        list: 匹配结果
    """
    # 向量相似度搜索
    query_vector = embedding_model.encode([query])
    distances, indices = index.search(query_vector, top_k * 2)
    
    # 结合TF-IDF权重
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(corpus):
            text = corpus[idx]
            # 计算TF-IDF权重
            tfidf_score = calculate_tfidf(query, text)
            # 综合相似度
            combined_score = (1 - distances[0][i]) * 0.7 + tfidf_score * 0.3
            results.append({
                "text": text,
                "score": combined_score,
                "index": idx
            })
    
    # 结果排序
    results.sort(key=lambda x: x["score"], reverse=True)
    
    return results[:top_k]
```

## 5. 错误处理规范

### 5.1 错误分类

| 错误类型 | 错误码 | 描述 |
|---------|-------|-----|
| 请求参数错误 | 400 | 请求参数格式错误或缺失 |
| 未找到资源 | 404 | 请求的资源不存在 |
| 服务器错误 | 500 | 服务器内部错误 |
| 模型错误 | 501 | LLM模型或向量模型错误 |
| 知识库错误 | 502 | 知识库操作错误 |

### 5.2 错误处理方法

```python
def handle_error(e):
    """统一错误处理
    
    参数:
        e: 异常对象
    
    返回:
        dict: 错误响应
    """
    if isinstance(e, ValueError):
        return {
            "code": 400,
            "message": "请求参数错误",
            "error": str(e)
        }
    elif isinstance(e, FileNotFoundError):
        return {
            "code": 404,
            "message": "未找到资源",
            "error": str(e)
        }
    elif isinstance(e, LLMError):
        return {
            "code": 501,
            "message": "模型错误",
            "error": str(e)
        }
    elif isinstance(e, KnowledgeBaseError):
        return {
            "code": 502,
            "message": "知识库错误",
            "error": str(e)
        }
    else:
        return {
            "code": 500,
            "message": "服务器内部错误",
            "error": "服务器遇到未知错误"
        }
```

## 6. 性能与安全要求

### 6.1 性能要求

- 查询响应时间：≤2秒
- 并发处理能力：≥100 QPS
- 向量检索延迟：≤500ms
- LLM生成延迟：≤1.5秒

### 6.2 安全要求

- 实现API接口认证
- 数据加密传输（HTTPS）
- 输入验证和过滤
- 防止SQL注入和XSS攻击
- 定期安全审计
- 限制请求频率

## 7. 部署与运行要求

### 7.1 环境要求

- Python 3.10+
- CUDA 11.0+（GPU支持）
- 内存：≥8GB
- 磁盘空间：≥10GB

### 7.2 依赖要求

- transformers
- torch
- faiss-cpu或faiss-gpu
- fastapi
- uvicorn
- numpy
- pandas

### 7.3 启动命令

```bash
# 开发环境
uvicorn model_service.app.main:app --reload --port 8000

# 生产环境
uvicorn model_service.app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

## 8. 监控与日志

### 8.1 监控指标

- 请求次数和响应时间
- 错误率和错误类型
- 模型加载状态
- 知识库大小
- 系统资源使用情况（CPU、内存、磁盘）

### 8.2 日志规范

```python
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='app.log'
)

logger = logging.getLogger(__name__)

# 记录日志
logger.info(f"处理查询: {query}")
logger.error(f"处理查询失败: {e}")
```

# 总结

本规范详细定义了系统的核心模块功能与接口，包括问答引擎、知识库管理、API接口设计等。这些规范为系统的实现提供了清晰的指导，确保了系统的一致性和可维护性。在实现过程中，应严格遵循这些规范，并根据实际情况进行适当的调整和优化。