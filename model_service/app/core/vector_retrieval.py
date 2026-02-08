# 向量检索模块实现

import os
import pickle
import faiss
import numpy as np

from model_service.config.settings import settings
from simple_vectorizer import SimpleVectorizer


class VectorRetrieval:
    """向量检索类
    
    负责管理向量索引和提供检索功能。
    """
    
    def __init__(self):
        """初始化向量检索模块"""
        self.index = None  # FAISS索引
        self.texts = []  # 文本数据列表
        self.vectorizer = None  # 向量生成器
        self.embedding_dim = settings.VECTOR_EMBEDDING_DIM
        
        # 加载向量生成器和索引
        self._load_vectorizer()
        self._load_index()
        self._load_texts()
    
    def _load_vectorizer(self):
        """加载向量生成器"""
        try:
            # 使用现有的SimpleVectorizer
            self.vectorizer = SimpleVectorizer()
            print("向量生成器加载成功！")
        except Exception as e:
            print(f"向量生成器加载失败: {e}")
            raise RuntimeError(f"Failed to load vectorizer: {str(e)}")
    
    def _load_index(self):
        """加载FAISS索引"""
        try:
            index_path = settings.VECTOR_STORE_PATH
            print(f"尝试加载FAISS索引: {index_path}")
            
            try:
                if os.path.exists(index_path):
                    # 尝试读取索引
                    self.index = faiss.read_index(index_path)
                    print(f"FAISS索引加载成功: {index_path}")
                else:
                    print(f"FAISS索引文件不存在: {index_path}")
                    # 创建新的索引
                    self._create_index()
            except Exception as read_error:
                print(f"读取索引文件失败，将创建新索引: {read_error}")
                # 忽略读取错误，创建新的索引
                self._create_index()
        except Exception as e:
            print(f"加载FAISS索引失败: {e}")
            # 不要抛出异常，允许服务启动
            print("无法加载索引，将在添加文本时自动创建")
            self.index = None
    
    def _load_texts(self):
        """加载文本数据"""
        try:
            texts_path = settings.KNOWLEDGE_TEXTS_PATH
            print(f"尝试加载文本数据: {texts_path}")
            
            if os.path.exists(texts_path):
                try:
                    with open(texts_path, 'rb') as f:
                        self.texts = pickle.load(f)
                    print(f"文本数据加载成功: {texts_path}")
                except Exception as read_error:
                    print(f"读取文本数据失败，将使用空列表: {read_error}")
                    self.texts = []
            else:
                print(f"文本数据文件不存在: {texts_path}")
                self.texts = []
        except Exception as e:
            print(f"加载文本数据失败: {e}")
            # 不要抛出异常，允许服务启动
            print("无法加载文本数据，将使用空列表")
            self.texts = []
    
    def _create_index(self):
        """创建新的FAISS索引"""
        try:
            # 创建一个空的FAISS索引
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            print(f"创建新的FAISS索引，维度: {self.embedding_dim}")
        except Exception as e:
            print(f"创建FAISS索引失败: {e}")
            raise RuntimeError(f"Failed to create FAISS index: {str(e)}")
    
    def build_index(self, texts: list):
        """构建向量索引
        
        参数:
            texts: 文本列表
        
        返回:
            bool: 构建是否成功
        """
        try:
            if not texts:
                raise ValueError("Texts cannot be empty")
            
            print("正在构建向量索引...")
            
            # 保存文本数据
            self.texts = texts
            
            # 生成向量嵌入
            embeddings = self.vectorizer.encode(texts)
            
            # 创建新的索引
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
            
            # 添加向量到索引
            self.index.add(embeddings)
            
            # 保存索引和文本数据
            self.save_index()
            self.save_texts()
            
            print(f"向量索引构建成功，包含 {len(texts)} 条文本")
            return True
            
        except Exception as e:
            print(f"构建向量索引失败: {e}")
            raise RuntimeError(f"Failed to build vector index: {str(e)}")
    
    def search(self, query: str, top_k: int = None) -> list:
        """搜索相关文本
        
        参数:
            query: 查询字符串
            top_k: 返回结果数量
        
        返回:
            list: ["text1", "text2", ...] 相关文本列表
        """
        if not query:
            raise ValueError("Query cannot be empty")
        
        if self.index is None or self.index.ntotal == 0:
            print("向量索引为空，无法进行检索")
            return []
        
        try:
            # 使用提供的参数或默认值
            top_k = top_k or settings.VECTOR_TOP_K
            
            # 生成查询向量
            query_vector = self.vectorizer.encode([query])
            
            # 搜索相似向量
            distances, indices = self.index.search(query_vector, top_k)
            
            # 获取搜索结果
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                # 检查索引是否有效（FAISS返回-1表示无效结果）
                if idx != -1 and idx < len(self.texts):
                    results.append(self.texts[idx])
            
            return results
            
        except Exception as e:
            print(f"搜索失败: {e}")
            raise RuntimeError(f"Failed to search: {str(e)}")
    
    def search_with_scores(self, query: str, top_k: int = None) -> list:
        """搜索相关文本并返回相似度分数
        
        参数:
            query: 查询字符串
            top_k: 返回结果数量
        
        返回:
            list: [{"text": "text", "score": 0.95}, ...] 相关文本和分数列表
        """
        if not query:
            raise ValueError("Query cannot be empty")
        
        if self.index is None or self.index.ntotal == 0:
            print("向量索引为空，无法进行检索")
            return []
        
        try:
            # 使用提供的参数或默认值
            top_k = top_k or settings.VECTOR_TOP_K
            
            # 生成查询向量
            query_vector = self.vectorizer.encode([query])
            
            # 搜索相似向量
            distances, indices = self.index.search(query_vector, top_k)
            
            # 获取搜索结果
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                distance = distances[0][i]
                # 检查索引是否有效（FAISS返回-1表示无效结果）
                if idx != -1 and idx < len(self.texts):
                    # 转换距离为相似度分数（0-1之间）
                    score = 1 / (1 + distance) if distance > 0 else 1.0
                    # 将numpy浮点数转换为原生Python浮点数以支持JSON序列化
                    results.append({
                        "text": self.texts[idx],
                        "score": float(score),
                        "distance": float(distance)
                    })
            
            return results
            
        except Exception as e:
            print(f"搜索失败: {e}")
            raise RuntimeError(f"Failed to search with scores: {str(e)}")
    
    def add_text(self, text: str):
        """添加单条文本到向量索引
        
        参数:
            text: 文本字符串
        """
        self.add_texts([text])
    
    def add_texts(self, texts: list):
        """添加文本到向量索引
        
        参数:
            texts: 文本列表
        """
        try:
            if not texts:
                raise ValueError("Texts cannot be empty")
            
            # 如果索引为空，构建新索引
            if self.index is None or self.index.ntotal == 0:
                self.build_index(texts)
                return
            
            # 生成新文本的向量嵌入
            new_embeddings = self.vectorizer.encode(texts)
            
            # 将新向量添加到索引
            self.index.add(new_embeddings)
            
            # 更新文本列表
            self.texts.extend(texts)
            
            # 保存更新后的索引和文本数据
            self.save_index()
            self.save_texts()
            
            print(f"成功添加 {len(texts)} 条文本到向量索引")
            
        except Exception as e:
            print(f"添加文本失败: {e}")
            raise RuntimeError(f"Failed to add texts: {str(e)}")
    
    def delete_text(self, index: int):
        """删除向量索引中的单条文本
        
        参数:
            index: 要删除的文本索引
        """
        self.delete_texts([index])
    
    def delete_texts(self, indices: list):
        """删除向量索引中的文本
        
        参数:
            indices: 要删除的文本索引列表
        """
        try:
            if not indices:
                raise ValueError("Indices cannot be empty")
            
            if self.index is None or self.index.ntotal == 0:
                raise RuntimeError("Vector index is empty")
            
            # 由于FAISS不支持直接删除，需要重建索引
            # 1. 获取剩余的文本和向量
            remaining_texts = [text for i, text in enumerate(self.texts) if i not in indices]
            
            # 2. 重建索引
            if remaining_texts:
                self.build_index(remaining_texts)
            else:
                # 如果没有剩余文本，清空索引
                self._create_index()
                self.texts = []
                self.save_index()
                self.save_texts()
            
            print(f"成功删除 {len(indices)} 条文本")
            
        except Exception as e:
            print(f"删除文本失败: {e}")
            raise RuntimeError(f"Failed to delete texts: {str(e)}")
    
    def clear_index(self):
        """清空向量索引
        """
        try:
            # 创建新的空索引
            self._create_index()
            # 清空文本列表
            self.texts = []
            # 保存空索引和空文本列表
            self.save_index()
            self.save_texts()
            print("向量索引已清空")
        except Exception as e:
            print(f"清空索引失败: {e}")
            raise RuntimeError(f"Failed to clear index: {str(e)}")
    
    def rebuild_index(self):
        """重建向量索引
        """
        try:
            if not self.texts:
                raise ValueError("No texts to rebuild index from")
            
            # 重新构建索引
            self.build_index(self.texts)
            print("向量索引重建成功")
        except Exception as e:
            print(f"重建索引失败: {e}")
            raise RuntimeError(f"Failed to rebuild index: {str(e)}")
    
    def save_index(self, path: str = None):
        """保存FAISS索引
        
        参数:
            path: 保存路径
        """
        try:
            path = path or settings.VECTOR_STORE_PATH
            
            # 确保目标目录存在
            index_dir = os.path.dirname(path)
            if not os.path.exists(index_dir):
                os.makedirs(index_dir, exist_ok=True)
                print(f"创建目录: {index_dir}")
            
            if self.index is not None:
                faiss.write_index(self.index, path)
                print(f"FAISS索引已保存到: {path}")
        except Exception as e:
            print(f"保存FAISS索引失败: {e}")
            raise RuntimeError(f"Failed to save FAISS index: {str(e)}")
    
    def save_texts(self, path: str = None):
        """保存文本数据
        
        参数:
            path: 保存路径
        """
        try:
            path = path or settings.KNOWLEDGE_TEXTS_PATH
            
            # 确保目标目录存在
            texts_dir = os.path.dirname(path)
            if not os.path.exists(texts_dir):
                os.makedirs(texts_dir, exist_ok=True)
                print(f"创建目录: {texts_dir}")
            
            with open(path, 'wb') as f:
                pickle.dump(self.texts, f)
            print(f"文本数据已保存到: {path}")
        except Exception as e:
            print(f"保存文本数据失败: {e}")
            raise RuntimeError(f"Failed to save texts: {str(e)}")
    
    def get_index_size(self) -> int:
        """获取索引中文本的数量
        
        返回:
            int: 文本数量
        """
        if self.index is not None:
            return self.index.ntotal
        return 0
    
    def get_texts_count(self) -> int:
        """获取文本列表的长度
        
        返回:
            int: 文本数量
        """
        return len(self.texts)


# 测试代码
if __name__ == "__main__":
    try:
        vector_retrieval = VectorRetrieval()
        
        # 测试索引信息
        print(f"索引中文本数量: {vector_retrieval.get_index_size()}")
        print(f"文本列表长度: {vector_retrieval.get_texts_count()}")
        
        # 测试搜索功能
        query = "报到时间"
        results = vector_retrieval.search(query, top_k=3)
        
        print(f"\n测试搜索:")
        print(f"查询: {query}")
        print("搜索结果:")
        for i, text in enumerate(results, 1):
            print(f"{i}. {text}")
        
        # 测试带分数的搜索
        results_with_scores = vector_retrieval.search_with_scores(query, top_k=3)
        
        print(f"\n测试带分数的搜索:")
        print(f"查询: {query}")
        print("搜索结果:")
        for i, result in enumerate(results_with_scores, 1):
            print(f"{i}. {result['text']} (相似度: {result['score']:.4f})")
            
    except Exception as e:
        print(f"测试失败: {e}")
