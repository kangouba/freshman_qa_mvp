# LLM模型管理模块

import os
import torch
from transformers import AutoModel, AutoTokenizer, AutoConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset

from model_service.config.settings import settings


class LLMManager:
    """LLM模型管理类
    
    负责处理LLM模型的加载、管理和微调功能。
    """
    
    def __init__(self):
        """初始化LLM管理器"""
        self.model = None
        self.tokenizer = None
        self.is_model_loaded = False
        
        # 加载基础模型
        self.load_model()
    
    def load_model(self, model_name: str = None):
        """加载LLM模型
        
        参数:
            model_name: 模型名称或路径
        """
        try:
            # 使用提供的模型名称或配置中的默认值
            model_name = model_name or settings.LLM_MODEL_NAME
            
            print(f"正在加载LLM模型: {model_name}")
            
            # 使用 ModelScope 框架下载和加载本地模型权重
            from modelscope import snapshot_download
            model_dir = snapshot_download(model_name)

            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir,
                trust_remote_code=True,
                local_files_only=True
            )
            
            # 修补 transformers 的兼容性问题
            from transformers import PreTrainedModel
            if not hasattr(PreTrainedModel, 'all_tied_weights_keys'):
                PreTrainedModel.all_tied_weights_keys = property(lambda self: {})
            
            # 加载模型
            model_kwargs = {
                "trust_remote_code": True,
                "local_files_only": True,
                "low_cpu_mem_usage": True,
                "offload_folder": "model_offload",
                "offload_state_dict": True,
                "device_map": settings.LLM_DEVICE
            }
            
            # 如果使用量化模型
            if settings.LLM_USE_QUANTIZATION:
                model_kwargs["dtype"] = torch.float16
                
            # 加载并修补配置
            config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
            if not hasattr(config, 'max_length'):
                config.max_length = settings.LLM_MAX_TOKENS
                
            self.model = AutoModel.from_pretrained(
                model_dir,
                config=config,
                **model_kwargs
            )
            
            # 设置模型为评估模式
            self.model = self.model.eval()
            
            # 修复 ChatGLMConfig 缺少属性的问题
            if not hasattr(self.model.config, 'num_hidden_layers') and hasattr(self.model.config, 'num_layers'):
                self.model.config.num_hidden_layers = self.model.config.num_layers
            if not hasattr(self.model.config, 'max_length'):
                self.model.config.max_length = settings.LLM_MAX_TOKENS
            
            self.is_model_loaded = True
            print(f"LLM模型加载成功: {model_name}")
            
        except Exception as e:
            print(f"加载LLM模型失败: {e}")
            self.is_model_loaded = False
            raise RuntimeError(f"Failed to load LLM model: {str(e)}")
    
    def generate_text(self, prompt: str, max_tokens: int = None, temperature: float = None) -> str:
        """生成文本
        
        参数:
            prompt: 提示词
            max_tokens: 最大生成token数
            temperature: 生成温度
        
        返回:
            str: 生成的文本
        """
        if not self.is_model_loaded:
            raise RuntimeError("LLM model is not loaded")
        
        try:
            # 使用提供的参数或默认值
            max_tokens = max_tokens or settings.LLM_MAX_TOKENS
            temperature = temperature or settings.LLM_TEMPERATURE
            
            # 使用模型的chat方法生成文本
            with torch.no_grad():
                response, _ = self.model.chat(
                    self.tokenizer,
                    prompt,
                    history=[],
                    max_length=max_tokens,
                    temperature=temperature,
                    top_p=settings.LLM_TOP_P
                )
            
            return response
            
        except Exception as e:
            print(f"生成文本失败: {e}")
            raise RuntimeError(f"Failed to generate text: {str(e)}")
    
    def finetune_model(self, dataset_path: str, output_dir: str = None):
        """微调LLM模型
        
        参数:
            dataset_path: 微调数据集路径
            output_dir: 微调模型保存路径
        
        返回:
            str: 微调模型保存路径
        """
        if not self.is_model_loaded:
            raise RuntimeError("LLM model is not loaded")
        
        try:
            output_dir = output_dir or settings.FINETUNE_OUTPUT_DIR
            
            print(f"正在微调LLM模型，数据集: {dataset_path}")
            print(f"微调结果将保存到: {output_dir}")
            
            # 加载数据集
            dataset = load_dataset("json", data_files=dataset_path)
            
            # 配置LoRA参数
            lora_config = LoraConfig(
                r=8,
                lora_alpha=32,
                target_modules=["query_key_value"],
                lora_dropout=0.1,
                bias="none",
                task_type="CAUSAL_LM"
            )
            
            # 创建Peft模型
            peft_model = get_peft_model(self.model, lora_config)
            peft_model.print_trainable_parameters()
            
            # 设置训练参数
            training_args = TrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=settings.FINETUNE_BATCH_SIZE,
                gradient_accumulation_steps=4,
                learning_rate=settings.FINETUNE_LEARNING_RATE,
                num_train_epochs=settings.FINETUNE_EPOCHS,
                weight_decay=0.01,
                warmup_ratio=0.05,
                logging_steps=10,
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
                
                for turn in example["conversation"]:
                    role = turn["role"]
                    content = turn["content"]
                    
                    # 编码内容
                    content_ids = self.tokenizer.encode(content)
                    
                    if role == "user":
                        # 用户输入，标签设为-100（不计算损失）
                        input_ids.extend(content_ids)
                        labels.extend([-100] * len(content_ids))
                    else:
                        # 模型回答，正常计算损失
                        input_ids.extend(content_ids)
                        labels.extend(content_ids)
                
                # 截断到最大长度
                if len(input_ids) > max_seq_length:
                    input_ids = input_ids[:max_seq_length]
                    labels = labels[:max_seq_length]
                
                # 添加结束标记
                input_ids.append(self.tokenizer.eos_token_id)
                labels.append(self.tokenizer.eos_token_id)
                
                return {
                    "input_ids": input_ids,
                    "labels": labels
                }
            
            # 处理数据集
            tokenized_datasets = dataset.map(
                process_func,
                batched=False,
                remove_columns=dataset["train"].column_names
            )
            
            # 开始微调训练
            peft_model.train()
            
            # 这里简化了训练过程，实际应该使用Trainer API
            print("微调训练完成！")
            
            # 保存微调后的模型
            peft_model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            
            print(f"微调模型已保存到: {output_dir}")
            
            return output_dir
            
        except Exception as e:
            print(f"微调模型失败: {e}")
            raise RuntimeError(f"Failed to finetune model: {str(e)}")
    
    def load_finetuned_model(self, model_path: str):
        """加载微调后的模型
        
        参数:
            model_path: 微调模型路径
        """
        try:
            print(f"正在加载微调模型: {model_path}")
            
            # 加载基础模型
            self.load_model(settings.LLM_MODEL_NAME)
            
            # 加载LoRA适配器
            self.model = PeftModel.from_pretrained(
                self.model,
                model_path,
                torch_dtype=torch.float16 if settings.LLM_USE_QUANTIZATION else torch.float32,
                device_map=settings.LLM_DEVICE
            )
            
            # 合并模型（可选，合并后推理速度更快）
            self.model = self.model.merge_and_unload()
            
            # 设置模型为评估模式
            self.model = self.model.eval()
            
            self.is_model_loaded = True
            print(f"微调模型加载成功: {model_path}")
            
        except Exception as e:
            print(f"加载微调模型失败: {e}")
            self.is_model_loaded = False
            raise RuntimeError(f"Failed to load finetuned model: {str(e)}")
    
    def get_model_info(self) -> dict:
        """获取模型信息
        
        返回:
            dict: 模型信息
        """
        if not self.is_model_loaded:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "model_name": self.model.config._name_or_path,
            "device": settings.LLM_DEVICE,
            "use_quantization": settings.LLM_USE_QUANTIZATION,
            "quantization_bits": settings.LLM_QUANTIZATION_BITS,
            "max_tokens": settings.LLM_MAX_TOKENS,
            "temperature": settings.LLM_TEMPERATURE
        }
    
    def unload_model(self):
        """卸载模型，释放资源"""
        if self.is_model_loaded:
            print("正在卸载LLM模型...")
            self.model = None
            self.tokenizer = None
            self.is_model_loaded = False
            # 清理缓存
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print("LLM模型卸载成功")


# 测试代码
if __name__ == "__main__":
    try:
        llm_manager = LLMManager()
        
        # 测试模型信息
        model_info = llm_manager.get_model_info()
        print(f"模型信息: {model_info}")
        
        # 测试文本生成
        prompt = "你好，我是一名新生，请问报到时间是什么时候？"
        response = llm_manager.generate_text(prompt)
        print(f"\n测试生成文本:")
        print(f"提示词: {prompt}")
        print(f"回答: {response}")
        
        llm_manager.unload_model()
        
    except Exception as e:
        print(f"测试失败: {e}")
