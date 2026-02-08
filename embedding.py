import faiss
import os
import pickle
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simple_vectorizer import SimpleVectorizer

# 使用与model_service相同的文件路径
DATA_PATH = "data/knowledge.txt"
INDEX_PATH = "C:/temp/freshman_qa/faiss.index"
TEXT_PATH = "C:/temp/freshman_qa/texts.pkl"

def build_index():
    model = SimpleVectorizer()  # 使用超简单向量生成器，避免网络依赖
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    embeddings = model.encode(texts)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    with open(TEXT_PATH, "wb") as f:
        pickle.dump(texts, f)

    print("✅ 向量知识库构建完成")

if __name__ == "__main__":
    build_index()
