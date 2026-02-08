# 基于n-gram的向量生成器，仅使用Python标准库和numpy
import numpy as np
import re


class SimpleVectorizer:
    """
    基于n-gram的向量生成器
    仅依赖Python标准库和numpy
    """
    
    def __init__(self, vector_size=None, n_gram_range=(2, 3)):
        # 向量维度
        self.vector_size = vector_size if vector_size is not None else 1024  # 增加向量维度以提高表示能力
        # n-gram范围
        self.n_gram_range = n_gram_range
        # 预定义的关键词列表，用于提高重要词汇的权重
        self.keywords = set([
            '图书馆', '开放时间', '奖学金', '申请', '新生', '报到', '军训', '宿舍', 
            '食堂', '校园卡', '特色菜品', '特色菜', '菜品', '就餐', '餐饮', 
            '医疗保险', '公共基础课', '就业指导', '心理咨询', '校园设施', 
            '学费缴纳', '社团招新', '课程表', '考试安排', '请假', '期末成绩'
        ])
        # 关键词权重
        self.keyword_weight = 5.0  # 增加关键词权重
    
    def _preprocess(self, text):
        """预处理文本"""
        # 去除标点符号和多余空格
        text = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', text)
        # 转换为小写
        text = text.lower()
        # 去除多余的空格
        text = re.sub(r'\s+', '', text)
        return text
    
    def _generate_ngrams(self, text):
        """生成n-gram特征"""
        ngrams = []
        # 生成所有n-gram（从n_gram_range[0]到n_gram_range[1]）
        for n in range(self.n_gram_range[0], self.n_gram_range[1] + 1):
            # 生成n-gram
            for i in range(len(text) - n + 1):
                ngram = text[i:i + n]
                ngrams.append(ngram)
        return ngrams
    
    def encode(self, texts):
        """将文本编码为向量"""
        if isinstance(texts, str):
            texts = [texts]
        
        vectors = []
        
        for text in texts:
            vector = np.zeros(self.vector_size, dtype=np.float32)
            
            # 预处理文本
            text = self._preprocess(text)
            
            # 生成n-gram
            ngrams = self._generate_ngrams(text)
            
            # 计算每个n-gram的权重，更长的n-gram有更高的权重
            ngram_weights = {}
            for ngram in ngrams:
                n_length = len(ngram)
                # 基础权重为1，长度越长权重越高
                base_weight = n_length / self.n_gram_range[1]
                ngram_weights[ngram] = ngram_weights.get(ngram, 0) + base_weight
            
            # 检查是否包含关键词并增加权重
            for keyword in self.keywords:
                if keyword in text:
                    # 直接为整个关键词分配高权重，而不是只给n-gram
                    hash_val = 0
                    for char in keyword:
                        hash_val = (hash_val * 31 + ord(char)) % self.vector_size
                    # 为关键词分配更高的权重
                    vector[hash_val] += self.keyword_weight
                    
                    # 同时为包含关键词的n-gram增加权重
                    keyword_ngrams = self._generate_ngrams(keyword)
                    for ngram in keyword_ngrams:
                        if ngram in ngram_weights:
                            ngram_weights[ngram] *= self.keyword_weight
            
            # 生成向量
            for ngram, weight in ngram_weights.items():
                # 使用n-gram的哈希值
                hash_val = 0
                for char in ngram:
                    hash_val = (hash_val * 31 + ord(char)) % self.vector_size
                vector[hash_val] += weight
            
            # 归一化向量
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            
            vectors.append(vector)
        
        return np.array(vectors)
