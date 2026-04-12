# 聊天API接口

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import asyncio

from model_service.app.api.knowledge_base_api import SearchResult

from model_service.app.core.qa_engine import QAEngine
from model_service.config.settings import settings

router = APIRouter(prefix="/chat", tags=["聊天"])

# 全局问答引擎实例（懒加载）
qa_engine = None


async def get_qa_engine():
    """获取问答引擎实例（懒加载）"""
    global qa_engine
    if qa_engine is None:
        try:
            def _init_engine():
                return QAEngine(llm_config={"use_llm": settings.USE_LLM})
            # 创建问答引擎实例，根据GPU可用性决定是否加载LLM
            qa_engine = await asyncio.to_thread(_init_engine)
            mode = "LLM + 向量检索" if settings.USE_LLM else "纯向量检索"
            print(f"问答引擎初始化成功！当前模式: {mode}")
        except Exception as e:
            print(f"问答引擎初始化失败: {e}")
            raise RuntimeError(f"Failed to initialize QA engine: {str(e)}")
    return qa_engine


class ChatRequest(BaseModel):
    """聊天请求模型"""
    query: str
    history: Optional[List[Dict[str, str]]] = None
    use_knowledge_base: Optional[bool] = True
    top_k: Optional[int] = None


class ChatResponse(BaseModel):
    """聊天响应模型"""
    answer: str
    source: str
    confidence: float
    context: Optional[List[SearchResult]] = None
    history: Optional[List[Dict[str, str]]] = None


class VoiceChatRequest(BaseModel):
    """语音聊天请求模型"""
    audio_data: str  # base64编码的音频数据
    language: Optional[str] = "zh-CN"
    history: Optional[List[Dict[str, str]]] = None
    use_knowledge_base: Optional[bool] = True
    top_k: Optional[int] = None


class VoiceChatResponse(BaseModel):
    """语音聊天响应模型"""
    answer: str
    audio_data: str  # base64编码的音频数据
    source: str
    confidence: float
    context: Optional[List[Dict[str, str]]] = None
    history: Optional[List[Dict[str, str]]] = None


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """文本聊天接口
    
    参数:
        query: 用户问题
        history: 聊天历史
        use_knowledge_base: 是否使用知识库
        top_k: 知识库检索结果数量
    
    返回:
        聊天响应
    """
    try:
        async def _do_chat():
            # 获取问答引擎实例
            engine = await get_qa_engine()
            
            def _process():
                return engine.process_query(
                    query=request.query,
                    history=request.history,
                    use_knowledge_base=request.use_knowledge_base,
                    top_k=request.top_k
                )
            
            # 使用多线程避免阻塞事件循环
            return await asyncio.to_thread(_process)
            
        # 设置超时等待
        result = await asyncio.wait_for(_do_chat(), timeout=60.0)
        
        return ChatResponse(
            answer=result["answer"],
            source=result["source"],
            confidence=result["confidence"],
            context=result["context"],
            history=result["history"]
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="请求处理超时（模型可能正在加载配置或需要更多生成计算时间，请稍后再试）。")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"聊天处理失败: {str(e)}")


@router.post("/voice", response_model=VoiceChatResponse)
async def voice_chat(request: VoiceChatRequest):
    """语音聊天接口
    
    参数:
        audio_data: 音频数据（base64编码）
        language: 语言类型
        history: 聊天历史
        use_knowledge_base: 是否使用知识库
        top_k: 知识库检索结果数量
    
    返回:
        语音聊天响应
    """
    try:
        # 获取问答引擎实例
        engine = await get_qa_engine()
        
        # TODO: 实现语音识别功能
        # 1. 将base64编码的音频数据转换为音频文件
        # 2. 使用语音识别服务将音频转换为文本
        # 3. 处理文本查询
        # 4. 使用语音合成服务将回答转换为音频
        
        # 临时实现：直接返回模拟数据
        result = engine.process_query(
            query="这是语音识别后的文本",
            history=request.history,
            use_knowledge_base=request.use_knowledge_base,
            top_k=request.top_k
        )
        
        return VoiceChatResponse(
            answer=result["answer"],
            audio_data="base64编码的音频数据",
            source=result["source"],
            confidence=result["confidence"],
            context=result["context"],
            history=result["history"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"语音聊天处理失败: {str(e)}")


@router.post("/clear_history")
async def clear_history():
    """清除聊天历史"""
    try:
        # TODO: 实现聊天历史清除功能
        return {"message": "聊天历史已清除"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"清除聊天历史失败: {str(e)}")


@router.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "service": "chat_api"}
