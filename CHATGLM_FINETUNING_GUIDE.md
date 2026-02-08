# 校园专属语料的 ChatGLM 模型微调流程与参数优化方法

## 1. 引言

本文档详细阐述了使用校园专属语料对 ChatGLM 模型进行微调的完整流程，包括数据准备、模型配置、微调方法选择、参数优化以及评估验证等环节。通过针对性的微调，可以使模型更好地理解和回答校园相关问题，提升智能咨询系统的服务质量。

## 2. 数据准备阶段

### 2.1 校园专属语料收集

**语料来源**：
- 学校官网信息（招生、教学、后勤等）
- 入学指南和学生手册
- 校园规章制度
- 常见问题解答（FAQ）
- 校园通知公告
- 教师和学生的问答记录

**数据类型**：
- 结构化数据（如表格、表单）
- 半结构化数据（如网页、文档）
- 非结构化数据（如文本、语音转录）

### 2.2 数据预处理

**步骤**：
1. **数据清洗**：
   - 去除重复内容
   - 处理缺失值
   - 纠正错误信息
   - 统一格式和术语

2. **数据标注**：
   ```json
   {
     "id": 1,
     "query": "报到时间是什么时候？",
     "answer": "报到时间为9月1日至9月3日，建议新生提前一天到达",
     "category": "报到",
     "source": "入学指南"
   }
   ```

3. **数据增强**：
   - 同义词替换
   - 句式变换
   - 回译增强
   - 生成相似问题

4. **数据划分**：
   - 训练集：70%
   - 验证集：20%
   - 测试集：10%

### 2.3 数据格式转换

将数据转换为 ChatGLM 微调所需的格式：

```json
[
  {
    "conversation": [
      {
        "role": "user",
        "content": "报到时间是什么时候？"
      },
      {
        "role": "assistant",
        "content": "报到时间为9月1日至9月3日，建议新生提前一天到达"
      }
    ]
  },
  ...
]
```

## 3. 模型选择与配置

### 3.1 基础模型选择

| 模型版本 | 参数规模 | 特点 | 适用场景 |
|---------|---------|------|---------|
| ChatGLM-6B | 60亿 | 基础版本，资源要求适中 | 中等规模部署 |
| ChatGLM-6B-int4 | 60亿（INT4量化） | 资源要求低，推理速度快 | 资源受限环境 |
| ChatGLM2-6B | 60亿 | 性能提升，支持更长上下文 | 主流选择 |
| ChatGLM2-6B-int4 | 60亿（INT4量化） | 平衡性能与资源消耗 | 推荐选择 |

### 3.2 微调方法选择

根据资源限制和需求选择合适的微调方法：

#### 3.2.1 LoRA (Low-Rank Adaptation)

**优势**：
- 仅训练少量参数（约0.1%-1%）
- 内存占用低
- 训练速度快
- 可与量化模型结合使用

**适用场景**：资源受限环境，需要快速迭代

#### 3.2.2 P-tuning v2

**优势**：
- 冻结大部分模型参数
- 仅训练前缀编码器
- 支持长文本理解

**适用场景**：文本理解类任务

#### 3.2.3 Full Fine-tuning

**优势**：
- 模型性能最佳
- 完全适配任务

**适用场景**：资源充足，对性能要求极高

## 4. 微调流程

### 4.1 环境配置

```bash
# 安装依赖
pip install transformers torch deepspeed accelerate peft datasets

# 安装 ChatGLM 依赖
pip install cpm_kernels sentencepiece
```

### 4.2 LoRA 微调示例

**配置文件（lora_config.json）**：

```json
{
  "peft_type": "LORA",
  "task_type": "CAUSAL_LM",
  "inference_mode": false,
  "r": 8,
  "lora_alpha": 32,
  "lora_dropout": 0.1,
  "target_modules": ["query_key_value"],
  "fan_in_fan_out": false,
  "bias": "none",
  "modules_to_save": ["lm_head", "embed_tokens"]
}
```

**训练脚本**：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import torch

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "THUDM/chatglm2-6b-int4",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("THUDM/chatglm2-6b-int4", trust_remote_code=True)

# 加载数据集
dataset = load_dataset("json", data_files="campus_corpus.json")

# 加载 LoRA 配置
lora_config = LoraConfig.from_json_file("lora_config.json")

# 创建 Peft 模型
model = get_peft_model(model, lora_config)

# 设置训练参数
training_args = TrainingArguments(
    output_dir="./chatglm2-6b-campus-lora",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_ratio=0.05,
    logging_steps=10,
    evaluation_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    fp16=True,
    dataloader_num_workers=4,
    report_to=["tensorboard"]
)

# 定义数据处理函数
def process_func(example):
    max_seq_length = 512
    input_ids, labels = [], []
    for i, turn in enumerate(example["conversation"]):
        role = turn["role"]
        content = turn["content"]
        content_ids = tokenizer.encode(content, add_special_tokens=(i == 0))
        if role == "user":
            input_ids.extend(content_ids)
            labels.extend([-100] * len(content_ids))
        else:
            input_ids.extend(content_ids)
            labels.extend(content_ids)
    # 截断
    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
    # 添加结束标记
    input_ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id)
    return {
        "input_ids": input_ids,
        "labels": labels
    }

# 处理数据集
tokenized_datasets = dataset.map(process_func, batched=False)

# 开始训练
trainer = torch.utils.data.DataLoader(
    tokenized_datasets["train"],
    batch_size=training_args.per_device_train_batch_size,
    shuffle=True,
    collate_fn=lambda x: {
        "input_ids": torch.tensor([i["input_ids"] for i in x]),
        "labels": torch.tensor([i["labels"] for i in x])
    }
)

model.train()
for epoch in range(training_args.num_train_epochs):
    for step, batch in enumerate(trainer):
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if step % training_args.logging_steps == 0:
            print(f"Epoch {epoch}, Step {step}, Loss: {loss.item()}")

# 保存模型
model.save_pretrained(training_args.output_dir)
tokenizer.save_pretrained(training_args.output_dir)
```

### 4.3 模型合并与导出

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 加载基础模型和分词器
base_model = AutoModelForCausalLM.from_pretrained(
    "THUDM/chatglm2-6b-int4",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("THUDM/chatglm2-6b-int4", trust_remote_code=True)

# 加载 LoRA 适配器
lora_model = PeftModel.from_pretrained(
    base_model,
    "./chatglm2-6b-campus-lora",
    torch_dtype=torch.float16,
    device_map="auto"
)

# 合并模型
merged_model = lora_model.merge_and_unload()

# 保存合并后的模型
merged_model.save_pretrained("./chatglm2-6b-campus-merged", max_shard_size="2GB")
tokenizer.save_pretrained("./chatglm2-6b-campus-merged")
```

## 5. 参数优化方法

### 5.1 关键参数调整

| 参数类型 | 参数名称 | 推荐值 | 说明 |
|---------|---------|-------|------|
| **学习率** | learning_rate | 2e-5 ~ 5e-5 | 控制模型权重更新速度 |
| **批量大小** | per_device_train_batch_size | 4 ~ 16 | 根据GPU内存调整 |
| **梯度累积** | gradient_accumulation_steps | 4 ~ 16 | 模拟更大批量大小 |
| **训练轮数** | num_train_epochs | 3 ~ 5 | 避免过拟合 |
| **权重衰减** | weight_decay | 0.01 | 防止权重过大 |
| **预热比例** | warmup_ratio | 0.05 | 学习率预热 |
| **LoRA秩** | r | 8 ~ 64 | 控制LoRA矩阵秩 |
| **LoRA缩放** | lora_alpha | 32 ~ 128 | 控制LoRA权重 |
| **LoRA dropout** | lora_dropout | 0.1 | 防止过拟合 |

### 5.2 优化策略

1. **学习率调度**：
   - 线性学习率衰减
   - 余弦学习率衰减
   - 多项式学习率衰减

2. **梯度优化**：
   - 梯度裁剪（避免梯度爆炸）
   - 混合精度训练（FP16/FP32）
   - 梯度检查点（减少内存使用）

3. **正则化技术**：
   - Dropout
   - L1/L2 正则化
   - Label Smoothing

## 6. 模型评估与验证

### 6.1 自动评估

**指标**：
- **困惑度（Perplexity）**：评估语言模型的生成质量
- **BLEU 分数**：评估生成文本与参考文本的相似度
- **ROUGE 分数**：评估摘要和长文本生成质量
- **METEOR 分数**：考虑同义词和词干的评估指标

**评估脚本**：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from evaluate import load

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "./chatglm2-6b-campus-merged",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("./chatglm2-6b-campus-merged", trust_remote_code=True)

# 加载测试集
test_dataset = load_dataset("json", data_files="test_corpus.json")

# 加载评估指标
bleu = load("bleu")
rouge = load("rouge")

# 评估函数
def evaluate_model(model, tokenizer, dataset):
    predictions = []
    references = []
    
    for example in dataset:
        query = example["query"]
        reference = example["answer"]
        
        # 生成回答
        with torch.no_grad():
            response, _ = model.chat(tokenizer, query, history=[])
        
        predictions.append(response)
        references.append([reference])
    
    # 计算指标
    bleu_score = bleu.compute(predictions=predictions, references=references)
    rouge_score = rouge.compute(predictions=predictions, references=references)
    
    return {
        "bleu": bleu_score,
        "rouge": rouge_score
    }

# 执行评估
results = evaluate_model(model, tokenizer, test_dataset["train"])
print("评估结果：")
print(f"BLEU: {results['bleu']}")
print(f"ROUGE: {results['rouge']}")
```

### 6.2 人工评估

**评估维度**：
- 准确性（回答是否正确）
- 相关性（回答是否与问题相关）
- 完整性（回答是否完整）
- 流畅性（回答是否自然流畅）
- 专业性（是否使用正确的校园术语）

**评分标准**：
- 5分：优秀（完全符合要求）
- 4分：良好（略有不足）
- 3分：一般（基本符合要求）
- 2分：较差（存在明显问题）
- 1分：差（完全不符合要求）

## 7. 部署与应用

### 7.1 模型部署

**部署方式**：
- 本地部署（适合小规模应用）
- 云服务部署（如阿里云、腾讯云）
- 容器化部署（Docker + Kubernetes）

**API 服务**：

```python
from fastapi import FastAPI, Request
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI()

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "./chatglm2-6b-campus-merged",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("./chatglm2-6b-campus-merged", trust_remote_code=True)

@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    query = data.get("query", "")
    if not query:
        return {"code": 400, "message": "请求参数错误", "error": "query参数不能为空"}
    
    try:
        with torch.no_grad():
            response, _ = model.chat(tokenizer, query, history=[])
        return {
            "code": 200,
            "message": "success",
            "data": {
                "answer": response,
                "source": "微调模型"
            }
        }
    except Exception as e:
        return {"code": 500, "message": "服务器内部错误", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 7.2 模型监控与维护

**监控指标**：
- 响应时间
- 错误率
- 资源使用情况（CPU、内存、GPU）
- 用户满意度

**维护策略**：
- 定期更新语料库
- 持续微调模型
- 修复已知问题
- 优化模型性能

## 8. 性能优化建议

1. **模型压缩**：
   - 量化（INT8/INT4）
   - 知识蒸馏
   - 剪枝

2. **推理优化**：
   - 使用 ONNX Runtime 或 TensorRT
   - 模型并行和流水线并行
   - 批量推理
   - 缓存机制

3. **硬件加速**：
   - GPU 加速（NVIDIA A100/A10）
   - TPU 加速
   - FPGA 加速

## 9. 结论与展望

通过本文档所述的微调流程和参数优化方法，可以有效地使用校园专属语料对 ChatGLM 模型进行定制化训练，使其更好地服务于高校智能咨询系统。未来可以进一步探索：

- 多模态微调（结合文本、图像、语音）
- 持续学习机制
- 联邦学习（保护数据隐私）
- 领域自适应技术

这些技术的应用将进一步提升模型的性能和适应性，为校园智能咨询系统提供更强大的支持。

## 10. 参考资料

1. ChatGLM-6B 官方文档：https://github.com/THUDM/ChatGLM-6B
2. LoRA: Low-Rank Adaptation of Large Language Models
3. Parameter-Efficient Fine-Tuning of Large Language Models
4. Hugging Face Transformers 文档：https://huggingface.co/docs/transformers/index
5. FastAPI 文档：https://fastapi.tiangolo.com/
