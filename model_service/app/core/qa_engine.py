# 问答引擎模块实现

import os
import sys
import torch
import numpy as np
from typing import List, Dict, Optional, Any

from model_service.app.core.llm_manager import LLMManager
from model_service.app.core.vector_retrieval import VectorRetrieval
from model_service.config.settings import settings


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
        self.llm_config = llm_config or {}
        self.retrieval_config = retrieval_config or {}
        
        # 加载配置
        self.top_k = self.retrieval_config.get("top_k", settings.VECTOR_TOP_K)
        self.use_llm = self.llm_config.get("use_llm", True)
        
        # 初始化核心组件
        self.llm_manager = None
        self.vector_retrieval = None
        self._load_components()
    
    def _load_components(self):
        """加载核心组件"""
        try:
            # 加载向量检索引擎
            self.vector_retrieval = VectorRetrieval()
            print("向量检索引擎加载成功！")
            
            # 加载LLM管理器
            if self.use_llm:
                self.llm_manager = LLMManager()
                print("LLM管理器加载成功！")
            else:
                self.llm_manager = None
        except Exception as e:
            print(f"核心组件加载失败: {e}")
            raise RuntimeError(f"Failed to initialize core components: {str(e)}")
    
    def process_query(self, query: str, history: Optional[List[Dict[str, str]]] = None, use_knowledge_base: Optional[bool] = True, top_k: Optional[int] = None) -> Dict:
        """处理用户查询
        
        参数:
            query: 用户查询字符串
            history: 聊天历史
            use_knowledge_base: 是否使用知识库
            top_k: 知识库检索结果数量
        
        返回:
            dict: {"answer": 回答内容, "source": 来源, "confidence": 置信度, "context": 相关上下文, "history": 聊天历史}
        """
        if not query:
            raise ValueError("Query cannot be empty")
        
        # 使用提供的参数或默认值
        current_top_k = top_k or self.top_k
        use_llm = self.use_llm  # 当前版本固定使用LLM
        
        # 初始化聊天历史
        chat_history = history or []
        
        try:
            context = []
            knowledge_sources = []
            
            # 从知识库检索相关内容
            if use_knowledge_base and self.vector_retrieval:
                knowledge_sources = self.vector_retrieval.search_with_scores(query, top_k=current_top_k)
                context = [item["text"] for item in knowledge_sources]

                # 如果知识库没有检索到结果或最高相似度太低，认为无法找到相关回答
                if not knowledge_sources:
                    # 若无检索结果，优先交由 LLM 回答（若启用并可用），否则返回未找到提示
                    if self.use_llm:
                        try:
                            if not self.llm_manager:
                                # 尝试懒加载 LLM 管理器
                                self.llm_manager = LLMManager()
                            prompt = self.generate_prompt(query, [])
                            raw_ans = self.llm_manager.generate_text(prompt)
                            ans = self.optimize_answer(raw_ans, [], query)
                            chat_history.append({"role": "user", "content": query})
                            chat_history.append({"role": "assistant", "content": ans})
                            return {
                                "answer": ans,
                                "source": "LLM",
                                "confidence": 0.5,
                                "context": [],
                                "history": chat_history
                            }
                        except Exception as e:
                            # 如果 LLM 不可用，回退到未找到提示
                            print(f"LLM 回答失败，回退到未找到提示: {e}")
                    chat_history.append({"role": "user", "content": query})
                    chat_history.append({"role": "assistant", "content": "未找到相关回答"})
                    return {
                        "answer": "未找到相关回答",
                        "source": "知识库",
                        "confidence": 0.0,
                        "context": [],
                        "history": chat_history
                    }

                # 判定相似度阈值（n-gram 向量化器对无关问题也会给出 0.3-0.4 的分数）
                top_score = max(item.get("score", 0.0) for item in knowledge_sources)
                if top_score < 0.3:
                    # 若配置允许使用 LLM，交由 LLM 回答并标注为回退
                    if self.use_llm:
                        try:
                            if not self.llm_manager:
                                self.llm_manager = LLMManager()
                            prompt = self.generate_prompt(query, []) + "\n\n注意：知识库未命中，请基于常识回答。"
                            raw_ans = self.llm_manager.generate_text(prompt)
                            ans = self.optimize_answer(raw_ans, [], query)
                            chat_history.append({"role": "user", "content": query})
                            chat_history.append({"role": "assistant", "content": ans})
                            return {
                                "answer": ans,
                                "source": "LLM (fallback)",
                                "confidence": float(top_score),
                                "context": [],
                                "history": chat_history
                            }
                        except Exception as e:
                            print(f"LLM 回退失败: {e}")
                    # 否则返回未找到提示
                    chat_history.append({"role": "user", "content": query})
                    chat_history.append({"role": "assistant", "content": "未找到相关回答"})
                    return {
                        "answer": "未找到相关回答",
                        "source": "知识库",
                        "confidence": float(top_score),
                        "context": [],
                        "history": chat_history
                    }
            
            # 只将相似度达标的上下文传给 LLM，避免无关信息干扰
            relevant_context = [item["text"] for item in knowledge_sources if item.get("score", 0) >= 0.3]
            context = relevant_context if relevant_context else context
            
            # 根据最高匹配分数决定是否需要 LLM 判断相关性
            # 0.38 以上即视为高置信度，直接基于上下文回答（n-gram 向量化器分数普遍偏低）
            self._high_confidence = (top_score >= 0.38)
            
            # 生成回答
            answer = self._generate_answer(query, context, chat_history)
            
            # 确定回答来源
            if use_knowledge_base and knowledge_sources:
                source = "知识库+LLM" if self.llm_manager else "知识库"
            else:
                source = "LLM" if self.llm_manager else "知识库"
            
            # 计算置信度
            confidence = self._calculate_confidence(answer, knowledge_sources)
            
            # 更新聊天历史
            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": answer})
            
            return {
                "answer": answer,
                "source": source,
                "confidence": confidence,
                "context": knowledge_sources,
                "history": chat_history
            }
        except Exception as e:
            print(f"处理查询失败: {e}")
            raise RuntimeError(f"Failed to process query: {str(e)}")
    
    def _generate_answer(self, query: str, context: List[str], history: List[Dict[str, str]]) -> str:
        """生成回答
        
        参数:
            query: 用户查询
            context: 相关知识
            history: 聊天历史
        
        返回:
            str: 生成的回答
        """
        # 如果没有LLM（纯向量检索模式），直接返回最匹配的知识库条目
        if not self.llm_manager:
            if not context:
                return "暂未查询到相关信息"
            # 返回最相关的知识条目，用换行分隔
            return self.optimize_answer("\n".join(context[:3]), context, query)

        # 生成提示词
        prompt = self.generate_prompt(query, context, history)

        # 调用LLM生成回答并做规范化
        try:
            response = self.llm_manager.generate_text(prompt)
            # 使用 optimize_answer 做后处理，确保格式简洁、与上下文匹配
            optimized = self.optimize_answer(response, context, query)
            return optimized
        except Exception as e:
            print(f"LLM生成回答失败: {e}")
            # 如果LLM调用失败，返回并规范化上下文信息
            raw = " ".join(context[:2]) if context else "暂未查询到相关信息"
            return self.optimize_answer(raw, context, query)
    
    def generate_prompt(self, query: str, context: List[str], history: List[Dict[str, str]]) -> str:
        """生成LLM提示词
        
        参数:
            query: 用户查询
            context: 相关知识
            history: 聊天历史
        
        返回:
            str: 提示词
        """
        # 构建上下文信息
        if context:
            context_text = "\n".join([f"[相关信息 {i+1}]: {text}" for i, text in enumerate(context)])
            high_confidence = getattr(self, '_high_confidence', False)
            
            if high_confidence:
                # 高置信度：知识库高度匹配，直接让 LLM 基于上下文回答，不给拒绝选项
                prompt_template = (
                    "你是一名高校新生入学咨询助手。请根据以下相关信息，简洁准确地回答用户问题。\n\n"
                    f"相关信息:\n{context_text}\n\n"
                    f"用户问题: {query}\n\n回答:"
                )
            else:
                # 低置信度：知识库匹配度不高，允许 LLM 判断是否相关
                prompt_template = (
                    "你是一名高校新生入学咨询助手，负责回答新生入学相关问题。\n"
                    "请仔细阅读下方【相关信息】，然后回答用户问题。\n\n"
                    f"相关信息:\n{context_text}\n\n"
                    f"用户问题: {query}\n\n"
                    "请根据上述相关信息简洁准确地回答。如果相关信息中完全没有涉及用户问题的内容，"
                    "则回答：抱歉，这个问题超出了我的知识范围，建议您咨询学校相关部门。\n\n回答:"
                )
        else:
            prompt_template = (
                "你是一名高校新生入学咨询助手。\n"
                "当前知识库中没有找到与问题相关的信息。\n"
                '请直接回答：抱歉，这个问题超出了我的知识范围，建议您咨询学校相关部门。\n\n'
                f"用户问题: {query}\n\n回答:"
            )
        
        return prompt_template
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算文本间的语义相似度
        
        参数:
            text1: 第一个文本
            text2: 第二个文本
        
        返回:
            float: 语义相似度分数（0-1）
        """
        try:
            # 使用向量检索引擎的向量生成器计算相似度
            if self.vector_retrieval and self.vector_retrieval.vectorizer:
                vectors = self.vector_retrieval.vectorizer.encode([text1, text2])
                similarity = np.dot(vectors[0], vectors[1])
                # 确保相似度在0-1范围内
                return max(0.0, min(1.0, similarity))
            else:
                # 回退到简单的关键词匹配
                words1 = set(text1.lower().split())
                words2 = set(text2.lower().split())
                if not words1 or not words2:
                    return 0.0
                return len(words1.intersection(words2)) / len(words1.union(words2))
        except Exception as e:
            print(f"计算语义相似度失败: {e}")
            # 回退到简单的关键词匹配
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            if not words1 or not words2:
                return 0.0
            return len(words1.intersection(words2)) / len(words1.union(words2))
    
    def _calculate_confidence(self, answer: str, knowledge_sources: List[Dict[str, Any]]) -> float:
        """计算回答置信度
        
        参数:
            answer: 生成的回答
            knowledge_sources: 知识库检索结果
        
        返回:
            float: 置信度（0-1）
        """
        if not knowledge_sources:
            return 0.7  # 没有知识库参考时的默认置信度
        
        # 基于知识库检索结果的相似度计算基础置信度
        avg_score = sum(item["score"] for item in knowledge_sources) / len(knowledge_sources)
        
        # 计算回答与知识库内容的语义相似度
        context_text = " ".join([item["text"] for item in knowledge_sources])
        semantic_similarity = self._calculate_semantic_similarity(answer, context_text)
        
        # 综合计算置信度（知识库匹配度占60%，语义相似度占40%）
        confidence = avg_score * 0.6 + semantic_similarity * 0.4
        
        # 确保置信度在合理范围内
        confidence = max(0.5, min(0.95, confidence))
        
        return confidence
    
    def _filter_relevant_context(self, query: str, knowledge_sources: List[Dict[str, Any]], threshold: float = 0.5) -> List[Dict[str, Any]]:
        """过滤相关上下文
        
        参数:
            query: 用户查询
            knowledge_sources: 知识库检索结果
            threshold: 相似度阈值
        
        返回:
            list: 过滤后的相关上下文
        """
        # 基于相似度阈值过滤
        filtered_context = [item for item in knowledge_sources if item["score"] >= threshold]
        
        # 如果过滤后结果太少，回退到原始结果
        if len(filtered_context) < 2 and len(knowledge_sources) >= 2:
            return knowledge_sources[:2]
        
        return filtered_context
    
    def optimize_answer(self, answer: str, context: List[str], query: str) -> str:
        """优化回答
        
        参数:
            answer: 原始回答
            context: 相关知识
            query: 用户查询
        
        返回:
            str: 优化后的回答
        """
        if not answer:
            return "暂未查询到相关信息"
        
        # 检查回答是否为空或包含默认回答
        if answer.strip() in ["暂未查询到相关信息", "我无法回答这个问题", "请提供更多信息"]:
            return "暂未查询到相关信息"
        
        # 直接返回 LLM 生成的回答，不再用拼接文本覆盖
        return answer
    
    def get_model_info(self) -> Dict:
        """获取模型信息
        
        返回:
            dict: 模型信息
        """
        if self.llm_manager:
            return self.llm_manager.get_model_info()
        else:
            return {"status": "not_loaded", "message": "LLM model is not initialized"}


# 测试代码
if __name__ == "__main__":
    # 创建QA引擎实例
    qa_engine = QAEngine()
    
    # 测试查询处理
    try:
        result = qa_engine.process_query("报到时间是什么时候？")
        print(f"查询结果: {result}")
    except Exception as e:
        print(f"测试失败: {e}")
