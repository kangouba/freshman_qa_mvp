#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库更新脚本
用于添加新的知识条目到系统知识库并更新向量索引
"""

import os
import sys
import pickle
import numpy as np

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simple_vectorizer import SimpleVectorizer
from model_service.app.core.vector_retrieval import VectorRetrieval
from model_service.config.settings import settings

def load_knowledge_from_file(file_path):
    """
    从文件中加载知识库内容
    
    参数:
        file_path: 知识库文件路径
        
    返回:
        list: 知识条目列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            # 按空行分割知识条目
            knowledge_list = [item.strip() for item in content.split('\n\n') if item.strip()]
        return knowledge_list
    except Exception as e:
        print(f"加载知识库文件失败: {e}")
        return []

def add_knowledge_entry(new_entry, knowledge_file_path):
    """
    向知识库文件中添加新的知识条目
    
    参数:
        new_entry: 新的知识条目
        knowledge_file_path: 知识库文件路径
        
    返回:
        bool: 添加是否成功
    """
    try:
        # 确保条目末尾没有换行符
        new_entry = new_entry.strip()
        
        # 检查文件是否存在
        if os.path.exists(knowledge_file_path):
            # 检查文件是否为空
            if os.path.getsize(knowledge_file_path) > 0:
                # 如果文件不为空，添加两个换行符作为分隔符
                with open(knowledge_file_path, 'a', encoding='utf-8') as f:
                    f.write('\n\n' + new_entry)
            else:
                # 如果文件为空，直接写入
                with open(knowledge_file_path, 'w', encoding='utf-8') as f:
                    f.write(new_entry)
        else:
            # 文件不存在，创建新文件
            with open(knowledge_file_path, 'w', encoding='utf-8') as f:
                f.write(new_entry)
        
        print(f"成功添加知识条目到文件: {knowledge_file_path}")
        return True
    except Exception as e:
        print(f"添加知识条目到文件失败: {e}")
        return False

def rebuild_vector_index(knowledge_list):
    """
    重新构建向量索引
    
    参数:
        knowledge_list: 知识条目列表
        
    返回:
        bool: 构建是否成功
    """
    try:
        # 创建向量检索实例
        vector_retrieval = VectorRetrieval()
        
        # 构建索引
        success = vector_retrieval.build_index(knowledge_list)
        
        if success:
            print(f"向量索引构建成功，包含 {len(knowledge_list)} 条知识")
            return True
        else:
            print("向量索引构建失败")
            return False
    except Exception as e:
        print(f"重新构建向量索引失败: {e}")
        return False

def test_new_knowledge(query):
    """
    测试新添加的知识是否可以被检索到
    
    参数:
        query: 测试查询字符串
    """
    try:
        # 创建向量检索实例
        vector_retrieval = VectorRetrieval()
        
        # 搜索相关文本
        results = vector_retrieval.search(query, top_k=3)
        
        print(f"\n测试查询: {query}")
        print("检索结果:")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result}")
        
        return results
    except Exception as e:
        print(f"测试新知识失败: {e}")
        return []

def main():
    """
    主函数
    """
    print("=== 知识库更新工具 ===")
    
    # 知识库文件路径
    knowledge_file = os.path.join(os.path.dirname(__file__), 'data', 'knowledge.txt')
    
    # 选择操作
    print("\n请选择要执行的操作:")
    print("1. 添加单条知识条目")
    print("2. 批量添加知识条目")
    print("3. 从知识库文件重建向量索引")
    print("4. 测试知识库检索")
    print("5. 退出")
    
    choice = input("\n请输入选项 (1-5): ")
    
    if choice == '1':
        # 添加单条知识条目
        new_entry = input("请输入新的知识条目: ")
        if add_knowledge_entry(new_entry, knowledge_file):
            # 加载更新后的知识库
            knowledge_list = load_knowledge_from_file(knowledge_file)
            # 重建索引
            if rebuild_vector_index(knowledge_list):
                # 测试
                query = input("请输入测试查询: ")
                test_new_knowledge(query)
    
    elif choice == '2':
        # 批量添加知识条目
        entries_file = input("请输入包含知识条目的文件路径: ")
        if os.path.exists(entries_file):
            # 加载批量条目
            batch_entries = load_knowledge_from_file(entries_file)
            if batch_entries:
                # 加载当前知识库
                current_entries = load_knowledge_from_file(knowledge_file)
                
                # 添加新条目
                added_count = 0
                for entry in batch_entries:
                    if entry not in current_entries:
                        if add_knowledge_entry(entry, knowledge_file):
                            added_count += 1
                
                if added_count > 0:
                    print(f"共添加了 {added_count} 条新的知识条目")
                    # 加载更新后的知识库
                    knowledge_list = load_knowledge_from_file(knowledge_file)
                    # 重建索引
                    rebuild_vector_index(knowledge_list)
                else:
                    print("没有新的知识条目需要添加")
            else:
                print("批量条目文件为空")
        else:
            print("批量条目文件不存在")
    
    elif choice == '3':
        # 从知识库文件重建向量索引
        knowledge_list = load_knowledge_from_file(knowledge_file)
        if knowledge_list:
            rebuild_vector_index(knowledge_list)
        else:
            print("知识库文件为空或加载失败")
    
    elif choice == '4':
        # 测试知识库检索
        query = input("请输入测试查询: ")
        test_new_knowledge(query)
    
    elif choice == '5':
        # 退出
        print("退出工具")
        sys.exit(0)
    
    else:
        print("无效的选项")

if __name__ == "__main__":
    main()
