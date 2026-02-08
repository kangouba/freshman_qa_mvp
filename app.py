from chatbot import ChatBot

def main():
    # 初始化聊天机器人，默认不加载 LLM 模型以节省内存
    bot = ChatBot(use_llm=True)
    print("🎓 高校新生入学智能咨询系统（输入 exit 退出）")

    while True:
        query = input("\n你：")
        if query.lower() == "exit":
            break

        answer = bot.chat(query)
        print("🤖：", answer)

if __name__ == "__main__":
    main()
