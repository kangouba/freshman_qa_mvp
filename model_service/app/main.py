# 模型服务层主应用

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
import os

from model_service.config.settings import settings
from model_service.app.api.chat_api import router as chat_router
from model_service.app.api.knowledge_base_api import router as knowledge_router

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(settings.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="校园问答系统 - 模型服务API",
    description="基于ChatGLM的校园智能问答系统模型服务层API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url=f"{settings.API_PREFIX}/openapi.json"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册API路由
app.include_router(chat_router, prefix=settings.API_PREFIX)
app.include_router(knowledge_router, prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    """根路径接口"""
    return {
        "message": "欢迎使用校园问答系统模型服务API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc"
    }


@app.get(f"{settings.API_PREFIX}/health")
async def health_check():
    """健康检查接口"""
    from datetime import datetime
    return {
        "status": "healthy",
        "service": "model_service",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "version": "1.0.0"
    }


@app.get("/info")
async def get_service_info():
    """获取服务信息接口"""
    return {
        "service_name": "校园问答系统 - 模型服务",
        "version": "1.0.0",
        "mode": "LLM + 向量检索" if settings.USE_LLM else "纯向量检索",
        "models": [
            {
                "name": settings.LLM_MODEL_NAME if settings.USE_LLM else "无（纯向量检索模式）",
                "device": settings.LLM_DEVICE,
                "use_quantization": settings.LLM_USE_QUANTIZATION,
                "use_llm": settings.USE_LLM
            }
        ],
        "api_prefix": settings.API_PREFIX,
        "vector_store": settings.VECTOR_STORE_PATH,
        "knowledge_base": settings.KNOWLEDGE_BASE_PATH
    }


if __name__ == "__main__":
    # 启动模型服务
    logger.info(f"启动模型服务...")
    logger.info(f"服务地址: http://{settings.SERVER_HOST}:{settings.SERVER_PORT}")
    logger.info(f"API文档: http://{settings.SERVER_HOST}:{settings.SERVER_PORT}/docs")
    if settings.USE_LLM:
        logger.info(f"模型: {settings.LLM_MODEL_NAME} (设备: {settings.LLM_DEVICE})")
    else:
        logger.info("当前无GPU，使用纯向量检索模式（不加载LLM模型）")
    
    uvicorn.run(
        "model_service.app.main:app",
        host=settings.SERVER_HOST,
        port=settings.SERVER_PORT,
        reload=settings.RELOAD,
        log_level="info"
    )
