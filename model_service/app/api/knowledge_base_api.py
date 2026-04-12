# 知识库管理API接口

from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from pydantic import BaseModel
from typing import List, Optional, Dict
import os

from model_service.app.core.vector_retrieval import VectorRetrieval
from model_service.config.settings import settings

router = APIRouter(prefix="/knowledge", tags=["知识库管理"])

# 初始化向量检索引擎
vector_retrieval = VectorRetrieval()


def _sync_qa_engine_index():
    """同步更新 QA 引擎中的向量检索实例，使新导入的知识立即生效"""
    try:
        from model_service.app.api.chat_api import qa_engine
        if qa_engine is not None and qa_engine.vector_retrieval is not None:
            qa_engine.vector_retrieval._load_index()
            qa_engine.vector_retrieval._load_texts()
            print("已同步更新 QA 引擎的向量索引")
    except Exception as e:
        print(f"同步 QA 引擎索引失败（不影响导入）: {e}")


class CorpusItem(BaseModel):
    """语料项模型"""
    id: Optional[str] = None
    text: str
    metadata: Optional[Dict[str, str]] = None


class CorpusBatchRequest(BaseModel):
    """批量语料请求模型"""
    items: List[CorpusItem]


class SearchRequest(BaseModel):
    """检索请求模型"""
    query: str
    top_k: Optional[int] = None
    threshold: Optional[float] = None


class SearchResult(BaseModel):
    """单条检索结果模型"""
    text: str
    score: float
    distance: float


class CorpusListItem(BaseModel):
    """语料列表项模型"""
    id: int
    text: str


class SearchResponse(BaseModel):
    """检索响应模型"""
    results: List[SearchResult]
    total: int


class KnowledgeBaseStats(BaseModel):
    """知识库统计信息"""
    total_documents: int
    index_size: Optional[int] = None
    embedding_dim: int


@router.post("/corpus", response_model=Dict[str, str])
async def add_corpus(item: CorpusItem):
    """添加单条语料
    
    参数:
        item: 语料项
    
    返回:
        操作结果
    """
    try:
        vector_retrieval.add_text(item.text)
        vector_retrieval.save_index()
        _sync_qa_engine_index()
        return {"message": "语料添加成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"添加语料失败: {str(e)}")


@router.post("/corpus/batch", response_model=Dict[str, str])
async def add_corpus_batch(request: CorpusBatchRequest):
    """批量添加语料
    
    参数:
        request: 批量语料请求
    
    返回:
        操作结果
    """
    try:
        texts = [item.text for item in request.items]
        vector_retrieval.add_texts(texts)
        vector_retrieval.save_index()
        _sync_qa_engine_index()
        return {"message": f"成功添加 {len(texts)} 条语料"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量添加语料失败: {str(e)}")


@router.delete("/corpus/{corpus_id}", response_model=Dict[str, str])
async def delete_corpus(corpus_id: int):
    """删除指定语料
    
    参数:
        corpus_id: 语料ID
    
    返回:
        操作结果
    """
    try:
        vector_retrieval.delete_text(corpus_id)
        vector_retrieval.save_index()
        return {"message": "语料删除成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除语料失败: {str(e)}")


@router.get("/corpus", response_model=List[CorpusListItem])
async def list_corpus(offset: int = 0, limit: int = 100):
    """列出语料
    
    参数:
        offset: 偏移量
        limit: 限制数量
    
    返回:
        语料列表
    """
    try:
        texts = vector_retrieval.texts
        total = len(texts)
        paginated_texts = texts[offset:offset+limit]
        
        return [
            CorpusListItem(id=idx + offset, text=text)
            for idx, text in enumerate(paginated_texts)
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"列出语料失败: {str(e)}")


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """检索语料
    
    参数:
        query: 检索查询
        top_k: 返回结果数量
        threshold: 相似度阈值
    
    返回:
        检索结果
    """
    try:
        results = vector_retrieval.search_with_scores(
            query=request.query,
            top_k=request.top_k
        )
        
        # 应用阈值过滤
        if request.threshold is not None:
            results = [r for r in results if r["score"] >= request.threshold]
        
        # 转换为SearchResult模型
        search_results = [
            SearchResult(text=result["text"], score=result["score"], distance=result["distance"])
            for result in results
        ]
        
        return SearchResponse(
            results=search_results,
            total=len(search_results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检索语料失败: {str(e)}")


@router.post("/import", response_model=Dict[str, str])
async def import_corpus(file: UploadFile = File(...)):
    """导入语料文件
    
    参数:
        file: 语料文件（仅支持 .txt 格式，条目之间用空行分隔）
    
    返回:
        操作结果
    """
    # 仅允许 txt 文件
    if file.filename and not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="仅支持 .txt 格式文件")

    try:
        # 读取文件内容
        content = await file.read()
        text = content.decode("utf-8").strip()

        if not text:
            raise HTTPException(status_code=400, detail="文件内容为空")

        # 按空行分割知识条目（与 knowledge.txt 格式一致）
        texts = [item.strip() for item in text.split("\n\n") if item.strip()]

        if not texts:
            raise HTTPException(status_code=400, detail="未解析到有效的知识条目")

        # 持久化到 knowledge.txt
        knowledge_file = settings.KNOWLEDGE_BASE_PATH
        try:
            if os.path.exists(knowledge_file) and os.path.getsize(knowledge_file) > 0:
                with open(knowledge_file, "a", encoding="utf-8") as f:
                    for entry in texts:
                        f.write("\n\n" + entry)
            else:
                with open(knowledge_file, "w", encoding="utf-8") as f:
                    f.write("\n\n".join(texts))
        except Exception as write_err:
            print(f"写入 knowledge.txt 失败（向量索引仍会更新）: {write_err}")

        # 添加到向量检索引擎
        vector_retrieval.add_texts(texts)
        vector_retrieval.save_index()

        # 同步到聊天用的 QA 引擎
        _sync_qa_engine_index()
        
        return {"message": f"成功导入 {len(texts)} 条语料"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导入语料失败: {str(e)}")


@router.delete("/clear", response_model=Dict[str, str])
async def clear_knowledge_base():
    """清空知识库
    
    返回:
        操作结果
    """
    try:
        vector_retrieval.clear_index()
        return {"message": "知识库已清空"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"清空知识库失败: {str(e)}")


@router.get("/stats", response_model=KnowledgeBaseStats)
async def get_knowledge_base_stats():
    """获取知识库统计信息
    
    返回:
        统计信息
    """
    try:
        total_documents = len(vector_retrieval.texts)
        index_size = None
        
        # 获取索引文件大小
        if os.path.exists(settings.VECTOR_STORE_PATH):
            index_size = os.path.getsize(settings.VECTOR_STORE_PATH)
        
        return KnowledgeBaseStats(
            total_documents=total_documents,
            index_size=index_size,
            embedding_dim=settings.VECTOR_EMBEDDING_DIM
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")


@router.post("/rebuild", response_model=Dict[str, str])
async def rebuild_index():
    """重建向量索引
    
    返回:
        操作结果
    """
    try:
        vector_retrieval.rebuild_index()
        return {"message": "向量索引重建成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重建索引失败: {str(e)}")


@router.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "service": "knowledge_base_api"}
