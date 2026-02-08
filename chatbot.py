## 增强版聊天机器人实现
import faiss
import pickle
import os
import torch
from simple_vectorizer import SimpleVectorizer  # 使用超简单向量生成器，避免网络依赖

# 仅在需要时导入transformers
from transformers import AutoModel, AutoTokenizer


class ChatBot:
    def __init__(self, use_llm=False):
        print("初始化聊天机器人...")
        
        # 加载嵌入模型（用于生成向量）
        self.embed_model = SimpleVectorizer()  # 使用超简单向量生成器，避免网络依赖
        print("嵌入模型加载完成")
        
        # 加载向量知识库
        self.load_knowledge_base()
        
        self.model = None
        self.tokenizer = None
        
        # 根据配置决定是否加载 LLM 模型
        if use_llm:
            print("正在加载 LLM 模型...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained("THUDM/chatglm2-6b-int4", trust_remote_code=True)
                self.model = AutoModel.from_pretrained(
                    "THUDM/chatglm2-6b-int4",
                    trust_remote_code=True,
                    dtype=torch.float16,  # 使用 float16 减少内存占用
                    low_cpu_mem_usage=True,  # 低 CPU 内存模式
                    offload_folder="model_offload",  # 模型权重卸载到磁盘的目录
                    offload_state_dict=True,  # 启用状态字典卸载
                    device_map='cpu'  # 使用 CPU 设备
                )
                # 设置模型为评估模式
                self.model = self.model.eval()
                # 修复 ChatGLMConfig 缺少 num_hidden_layers 的问题（兼容新版本 transformers）
                if not hasattr(self.model.config, 'num_hidden_layers'):
                    self.model.config.num_hidden_layers = self.model.config.num_layers
                print("LLM 模型加载完成！")
            except Exception as e:
                print(f"加载 LLM 模型失败: {e}")
                print("程序将回退到仅使用向量检索模式")
                self.model = None
        else:
            print("未加载 LLM 模型，将使用向量检索模式")
        
        print("聊天机器人初始化完成！")

    def load_knowledge_base(self):
        """加载向量知识库"""
        try:
            # 检查知识库文件是否存在
            if not os.path.exists("data/faiss.index") or not os.path.exists("data/texts.pkl"):
                raise FileNotFoundError("知识库文件不存在")
            
            # 加载FAISS索引和文本数据
            self.index = faiss.read_index("data/faiss.index")
            
            with open("data/texts.pkl", "rb") as f:
                self.texts = pickle.load(f)
                
            print(f"加载向量知识库成功，包含 {len(self.texts)} 条知识")
            
        except Exception as e:
            print(f"加载知识库失败: {e}")
            print("请先运行 python embedding.py 生成知识库")
            raise

    def search(self, query, top_k=3):
        """真正的相似度搜索实现"""
        # 生成查询向量
        query_vector = self.embed_model.encode([query])
        
        # 使用FAISS索引进行相似度搜索
        distances, indices = self.index.search(query_vector, top_k)
        
        # 获取搜索结果
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            distance = distances[0][i]
            if idx < len(self.texts):  # 确保索引有效
                # 添加距离信息用于调试
                results.append({
                    'text': self.texts[idx],
                    'distance': distance
                })
        
        # 根据距离排序（距离越小越相似）
        results.sort(key=lambda x: x['distance'])
        
        # 返回排序后的文本结果
        return [result['text'] for result in results]

    def _generate_prompt(self, query, relevant_knowledge):
        """生成 LLM 输入提示词"""
        context = "\n".join(relevant_knowledge)
        
        prompt = f"""根据以下关于高校新生入学的规定，回答用户的问题。

规定内容：
{context}

用户问题：{query}

请基于上述规定内容，用中文简洁明了地回答用户问题，不要添加任何额外信息。"""
        
        return prompt
    
    def chat(self, query):
        """生成智能回答"""
        print("正在搜索相关知识...")
        
        # 搜索相关知识
        relevant_knowledge = self.search(query)
        
        if not relevant_knowledge:
            return "暂未查询到相关规定"
        
        # 如果 LLM 模型加载成功，使用 LLM 生成更智能的回答
        if self.model:
            print("使用 LLM 生成智能回答...")
            try:
                # 生成提示词
                prompt = self._generate_prompt(query, relevant_knowledge)
                
                # 使用模型生成回答 - 使用模型自带的chat方法，这是与ChatGLM最兼容的方式
                with torch.no_grad():
                    response, _ = self.model.chat(self.tokenizer, prompt, history=[])
                
                return response
            except AttributeError as e:
                if 'NoneType' in str(e) and 'shape' in str(e):
                    print("使用 LLM 生成回答失败: ChatGLM2模型与新版本transformers库存在兼容性问题")
                    print("建议: 可以尝试降级transformers库到4.30.x版本，或使用其他兼容的LLM模型")
                else:
                    print(f"使用 LLM 生成回答失败: {e}")
                print("回退到向量检索模式")
            except Exception as e:
                print(f"使用 LLM 生成回答失败: {e}")
                print("回退到向量检索模式")
        
        # 否则，直接返回向量检索结果
        answer = "\n".join(relevant_knowledge)
        return answer


if __name__ == "__main__":
    # 测试聊天机器人
    bot = ChatBot()
    print("\n测试查询：报到时间")
    print("回答：", bot.chat("报到时间"))