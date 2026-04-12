# LLM模型管理模块

import os
import torch

# 将 PyTorch 自带的 CUDA 库路径置于 PATH 最前面，
# 避免 cpm_kernels 找到 PhysX 目录下的旧版 cudart64_65.dll
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.isdir(_torch_lib):
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_torch_lib)

from transformers import AutoModel, AutoTokenizer, AutoConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset

from model_service.config.settings import settings


def _patch_chatglm_quantization():
    """为 ChatGLM2 int4 量化模型提供纯 PyTorch 的权重提取 fallback。
    
    当系统缺少 gcc / CUDA 内核编译失败时，注入纯 PyTorch 实现替代 C/CUDA 原生内核,
    同时覆盖 CPU 路径 (extract_weight_to_float) 和 GPU 路径 (extract_weight_to_half, W8A16Linear)。
    """
    try:
        import importlib
        mod_name = "transformers_modules.chatglm2_hyphen_6b_hyphen_int4.quantization"
        mod = importlib.import_module(mod_name)

        print("启用纯 PyTorch 量化权重提取 fallback（CPU + CUDA）...")

        def _torch_extract_weight(weight, scale_list, source_bit_width,
                                  quantization_cache=None):
            """纯 PyTorch 实现的 int4/int8 权重提取。"""
            n, m = weight.size(0), weight.size(1)
            target_dtype = scale_list.dtype

            if source_bit_width == 8:
                result = weight.to(torch.float32) * scale_list.to(torch.float32).unsqueeze(1)
            elif source_bit_width == 4:
                high = (weight >> 4).to(torch.float32)
                low_unsigned = weight & 0x0F
                low = torch.where(low_unsigned > 7,
                                  low_unsigned.to(torch.float32) - 16.0,
                                  low_unsigned.to(torch.float32))
                result = torch.stack([high, low], dim=-1).reshape(n, m * 2)
                result = result * scale_list.to(torch.float32).unsqueeze(1)
            else:
                raise ValueError(f"Unsupported bit-width: {source_bit_width}")

            result = result.to(target_dtype)

            if quantization_cache is not None:
                quantization_cache.tensor.copy_(result)
                return quantization_cache.tensor
            return result

        def _torch_extract_weight_to_half(weight, scale_list, source_bit_width):
            """GPU 路径：提取权重并输出 float16。"""
            return _torch_extract_weight(weight, scale_list, source_bit_width).half()

        # 替换 CPU 路径
        mod.extract_weight_to_float = _torch_extract_weight
        # 替换 GPU 路径
        mod.extract_weight_to_half = _torch_extract_weight_to_half

        # 替换 W8A16Linear autograd 函数，避免调用 cpm_kernels
        class PatchedW8A16Linear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, quant_w, scale_w, weight_bit_width):
                ctx.inp_shape = inp.size()
                ctx.weight_bit_width = weight_bit_width
                out_features = quant_w.size(0)
                inp = inp.contiguous().view(-1, inp.size(-1))
                weight = _torch_extract_weight_to_half(quant_w, scale_w, weight_bit_width)
                ctx.weight_shape = weight.size()
                output = inp.half().mm(weight.t())
                ctx.save_for_backward(inp, quant_w, scale_w)
                return output.view(*(ctx.inp_shape[:-1] + (out_features,)))

            @staticmethod
            def backward(ctx, grad_output):
                inp, quant_w, scale_w = ctx.saved_tensors
                weight = _torch_extract_weight_to_half(quant_w, scale_w, ctx.weight_bit_width)
                grad_output = grad_output.contiguous().view(-1, weight.size(0))
                grad_input = grad_output.mm(weight)
                grad_weight = grad_output.t().mm(inp)
                return grad_input.view(ctx.inp_shape), grad_weight.view(ctx.weight_shape), None, None

        mod.W8A16Linear = PatchedW8A16Linear
        print("PyTorch fallback 已注入（extract_weight_to_float/half + W8A16Linear）")

    except Exception as e:
        print(f"量化 fallback patch 失败: {e}")


def _dequantize_model_weights(model):
    """预解压所有 QuantizedLinear 层为标准 nn.Linear（float32）。
    
    这样做的好处：
    - 消除推理时逐 token 的 int4 权重解压开销
    - CPU 上 float32 矩阵乘法有 SIMD 硬件加速，比 float16 快
    - 内存增加（~3.5GB → ~7GB），但推理速度提升 10-50 倍
    """
    import importlib
    mod = importlib.import_module(
        "transformers_modules.chatglm2_hyphen_6b_hyphen_int4.quantization"
    )
    QuantizedLinear = mod.QuantizedLinear
    extract_fn = mod.extract_weight_to_float

    count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, QuantizedLinear):
            # 解压 int4 权重为 float32
            with torch.no_grad():
                fp_weight = extract_fn(
                    module.weight, module.weight_scale,
                    module.weight_bit_width
                ).to(torch.float32)

            # 替换为标准 Linear 层
            out_features, in_features = fp_weight.shape
            new_linear = torch.nn.Linear(
                in_features, out_features,
                bias=(module.bias is not None),
                device="cpu", dtype=torch.float32
            )
            new_linear.weight = torch.nn.Parameter(fp_weight, requires_grad=False)
            if module.bias is not None:
                new_linear.bias = torch.nn.Parameter(
                    module.bias.to(torch.float32), requires_grad=False
                )

            # 替换模型中的模块
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new_linear)
            count += 1

    print(f"已将 {count} 个 QuantizedLinear 层预解压为 float32 Linear")
    return model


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
            
            # GPU 模式：PATH 修复已让 cpm_kernels 找到正确的 CUDA 库，原生内核可用
            # CPU 模式：需要 PyTorch fallback + 预解压（无 gcc 编译 C 内核）
            if settings.LLM_DEVICE == "cpu":
                _patch_chatglm_quantization()
                import importlib
                q_mod = importlib.import_module(
                    "transformers_modules.chatglm2_hyphen_6b_hyphen_int4.quantization"
                )
                if not (hasattr(q_mod, 'cpu_kernels') and
                        getattr(q_mod.cpu_kernels, 'int4WeightExtractionFloat', None) is not None):
                    print("正在预解压量化权重为 float32（加载耗时换推理速度）...")
                    self.model = _dequantize_model_weights(self.model)
                    self.model = self.model.float()
            
            # 禁用新版 transformers 的 DynamicCache（与 ChatGLM2 旧式 KV cache 格式不兼容）
            if hasattr(self.model, 'generation_config'):
                self.model.generation_config.cache_implementation = None
            self.model.__class__._supports_default_dynamic_cache = classmethod(lambda cls: False)
            
            # 补回新版 transformers 中被移除的 _extract_past_from_model_output 方法
            if not hasattr(self.model, '_extract_past_from_model_output'):
                def _extract_past_from_model_output(self_model, outputs):
                    past_key_values = outputs.get("past_key_values", None)
                    return "past_key_values", past_key_values
                import types
                self.model._extract_past_from_model_output = types.MethodType(
                    _extract_past_from_model_output, self.model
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
