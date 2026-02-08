# 检查chatbot.py文件的内容和编码

try:
    # 尝试以不同编码读取文件
    encodings = ['utf-8', 'gbk', 'latin-1']
    
    for encoding in encodings:
        try:
            with open('chatbot.py', 'r', encoding=encoding) as f:
                content = f.read()
            
            print(f"=== 使用{encoding}编码读取文件 ===")
            print(f"文件长度: {len(content)} 字符")
            print(f"前100个字符: {content[:100]}...")
            print(f"包含'class ChatBot': {'class ChatBot' in content}")
            print(f"包含'__init__': {'__init__' in content}")
            print()
            
        except Exception as e:
            print(f"使用{encoding}编码读取失败: {e}")
            print()
            
    # 使用二进制模式读取文件头
    with open('chatbot.py', 'rb') as f:
        header = f.read(20)
    
    print("=== 文件二进制头信息 ===")
    print(f"文件头字节: {header}")
    print(f"是否包含BOM (\xEF\xBB\xBF): {header.startswith(b'\xEF\xBB\xBF')}")
    
    # 尝试执行文件内容
    print("\n=== 尝试执行文件内容 ===")
    exec(open('chatbot.py', 'r', encoding='utf-8').read())
    print("文件执行成功")
    print("执行后可用的全局变量:", [var for var in globals() if not var.startswith('__')])
    
except Exception as e:
    print(f"检查过程中出现错误: {e}")
    import traceback
    traceback.print_exc()