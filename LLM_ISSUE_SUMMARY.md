# LLM模型使用问题分析与解决方案

## 问题原因

经过详细测试，发现无法使用LLM生成回答的主要原因是：

### 1. **版本兼容性问题**
ChatGLM2-6B-int4模型与当前环境中的新版本transformers库存在兼容性冲突。具体错误：
```
AttributeError: 'NoneType' object has no attribute 'shape'
```

这个错误发生在模型生成回答时，transformers库尝试访问`past_key_values[0][0].shape[0]`，但`past_key_values`为None。这是因为ChatGLM2使用的是旧版本的transformers API，而当前环境使用的是新版本（推测≥4.31）。

### 2. **模型加载与执行的差异**
- **模型加载**：可以成功从Hugging Face下载并加载模型（约3GB）
- **模型执行**：在执行模型生成任务时失败

## 已采取的措施

1. **修复配置兼容性**：在模型加载后添加了缺失的配置属性
```python
# 修复 ChatGLMConfig 缺少 num_hidden_layers 的问题
if not hasattr(self.model.config, 'num_hidden_layers'):
    self.model.config.num_hidden_layers = self.model.config.num_layers
```

2. **优化错误处理**：
   - 添加了详细的错误捕获机制
   - 提供了更友好的错误信息
   - 确保在LLM生成失败时能自动回退到向量检索模式

3. **增强用户体验**：
   - 明确显示当前使用的模式（LLM或向量检索）
   - 提供了问题排查的建议

## 解决方案建议

### 方案1：降级transformers库（推荐）
将transformers库降级到与ChatGLM2兼容的版本（4.30.x系列）：
```bash
py -m pip install transformers==4.30.2
```

### 方案2：使用其他兼容的LLM模型
如果不想降级transformers库，可以尝试使用其他与新版本库兼容的中文LLM模型，例如：
- `baichuan-inc/Baichuan-7B-Chat`
- `Qwen/Qwen-7B-Chat`
- 本地部署的LLM服务（如Ollama）

### 方案3：继续使用向量检索模式
当前系统已经实现了完整的向量检索功能：
- 包含20条知识库内容
- 使用本地向量生成器（无网络依赖）
- 实现了真正的相似度搜索算法

## 系统现状

当前系统：
- ✅ 向量检索功能完全正常
- ✅ LLM模型可以成功加载（仅需3GB内存）
- ✅ 当LLM生成失败时会自动回退到向量检索模式
- ✅ 支持中文问题输入和回答

## 测试结果

系统可以正常回答以下问题：
- 报到时间是什么时候？
- 如何申请宿舍？
- 学费多少？
- 需要带哪些证件？

虽然无法使用LLM生成更智能的回答，但向量检索模式可以提供准确的知识库内容。