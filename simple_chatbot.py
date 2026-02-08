import faiss
import pickle
from sentence_transformers import SentenceTransformer


class SimpleChatBot:
    def __init__(self):
        print("正在初始化简单对话机器人...")
        
        # ========= 向量模型（CPU，快速加载） =========
        self.embed_model = SentenceTransformer(
            "BAAI/bge-large-zh",
            device="cpu"
        )
        print("向量模型加载完成")

        # ========= 加载向量知识库 =========
        try:
            self.index = faiss.read_index("data/faiss.index")
            with open("data/texts.pkl", "rb") as f:
                self.texts = pickle.load(f)
            print("向量知识库加载完成")
        except Exception as e:
            print(f"加载向量知识库失败: {e}")
            print("请先运行 python embedding.py 生成知识库")
            raise

    def search(self, query, top_k=3):
        """搜索相关文档"""
        q_emb = self.embed_model.encode([query])
        D, I = self.index.search(q_emb, top_k)
        
        # 获取相关度高于阈值的文档
        results = []
        for distance, idx in zip(D[0], I[0]):
            if distance < 0.5:  # 设置相关度阈值
                results.append(self.texts[idx])
        
        return results

    def chat(self, query):
        """简单的基于检索结果的回答生成"""
        docs = self.search(query)
        
        if not docs:
            return "暂未查询到相关规定"
        
        # 将检索到的文档合并为回答
        answer = "\n".join(docs)
        return answer


def main():
    """主函数"""
    try:
        bot = SimpleChatBot()
        print("\n🎓 高校新生入学智能咨询系统（输入 exit 退出）")
        
        while True:
            query = input("\n你：")
            if query.lower() == "exit":
                break
            
            answer = bot.chat(query)
            print("🤖：", answer)
            
    except Exception as e:
        print(f"程序运行出错: {e}")


if __name__ == "__main__":
    main()