# 本地简单向量生成器，避免从Hugging Face下载模型
import numpy as np
import jieba


class LocalVectorizer:
    """
    本地向量生成器，使用简单的字符频率方法生成向量
    完全避免网络依赖，适合离线环境使用
    """
    
    def __init__(self, vocab_size=500):
        self.vocab_size = vocab_size
        self.vocab = None
        self._build_vocab()
    
    def _build_vocab(self):
        """构建简单的中文词汇表"""
        # 常用汉字列表
        common_chars = "的一了是我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"
        # 常用词语列表
        common_words = ["学校", "新生", "报到", "宿舍", "食堂", "课程", "学费", "图书馆", "校园", "入学", "军训", "班级", "老师", "同学", "考试", "成绩", "奖学金", "社团", "活动", "毕业"]
        
        # 构建词汇表
        self.vocab = {}
        idx = 0
        
        # 添加常用汉字
        for char in common_chars:
            if idx < self.vocab_size:
                self.vocab[char] = idx
                idx += 1
        
        # 添加常用词语
        for word in common_words:
            if idx < self.vocab_size:
                self.vocab[word] = idx
                idx += 1
    
    def encode(self, texts, show_progress_bar=False):
        """将文本编码为向量"""
        if isinstance(texts, str):
            texts = [texts]
        
        vectors = []
        
        for text in texts:
            vector = np.zeros(self.vocab_size, dtype=np.float32)
            
            # 使用jieba分词
            words = jieba.lcut(text)
            
            # 统计词频
            for word in words:
                if word in self.vocab:
                    vector[self.vocab[word]] += 1
            
            # 归一化向量
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            
            vectors.append(vector)
        
        return np.array(vectors)
