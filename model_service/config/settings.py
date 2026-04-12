# 模型服务层配置文件
import os
import torch

class Settings:
    """系统配置类"""
    
    # 服务器配置
    SERVER_HOST = "0.0.0.0"
    SERVER_PORT = 8000
    RELOAD = True  # 开发模式下启用热重载
    
    # 模型配置
    LLM_MODEL_NAME = "ZhipuAI/chatglm2-6b-int4"  # 更改为 ModelScope 的缓存模型名称
    LLM_USE_QUANTIZATION = True  # 是否使用量化模型
    LLM_QUANTIZATION_BITS = 4  # 量化位数（4或8）
    LLM_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 自动检测设备
    USE_LLM = torch.cuda.is_available()  # 有GPU时使用LLM，无GPU时仅用向量检索
    LLM_MAX_TOKENS = 2048  # 最大生成 token 数
    LLM_TEMPERATURE = 0.7  # 生成温度
    LLM_TOP_P = 0.95  # 核采样参数
    
    # 向量检索配置
    # 使用完全ASCII的临时目录，避免FAISS路径问题
    DATA_DIR = "C:\\temp\\freshman_qa"
    
    # 确保目录存在
    os.makedirs(DATA_DIR, exist_ok=True)
    
    VECTOR_STORE_PATH = os.path.join(DATA_DIR, "faiss.index")  # 向量索引路径
    VECTOR_EMBEDDING_DIM = 512  # 嵌入维度
    VECTOR_TOP_K = 3  # 检索结果数量
    
    # 知识库配置
    KNOWLEDGE_BASE_PATH = os.path.join(DATA_DIR, "knowledge.txt")  # 知识库路径
    KNOWLEDGE_TEXTS_PATH = os.path.join(DATA_DIR, "texts.pkl")  # 文本数据路径
    
    # 微调配置
    FINETUNE_BATCH_SIZE = 4  # 微调批量大小
    FINETUNE_LEARNING_RATE = 2e-5  # 微调学习率
    FINETUNE_EPOCHS = 3  # 微调训练轮数
    FINETUNE_OUTPUT_DIR = "./finetuned_model"  # 微调模型保存路径
    
    # API配置
    API_PREFIX = "/api"  # API接口前缀
    API_TIMEOUT = 30  # API超时时间（秒）
    
    # 日志配置
    LOG_LEVEL = "INFO"  # 日志级别
    LOG_FILE = "app.log"  # 日志文件路径
    
    # 安全配置
    CORS_ORIGINS = ["http://localhost:5173", "http://localhost:3000"]  # 明确允许前端开发服务器URL
    API_KEY_REQUIRED = False  # 是否需要API密钥
    
    # 性能配置
    USE_CACHE = True  # 是否使用缓存
    CACHE_SIZE = 1000  # 缓存大小
    
    # 调试配置
    DEBUG = True  # 是否启用调试模式
    SHOW_STACKTRACE = True  # 是否显示堆栈跟踪


# 创建配置实例
settings = Settings()
