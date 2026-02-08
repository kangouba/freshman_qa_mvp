# 新生问答助手系统

一个基于Vue3和FastAPI的智能问答系统，专为新生提供校园信息咨询服务。

## 技术栈

### 前端
- Vue 3
- Vite
- JavaScript

### 后端
- Python 3
- FastAPI
- Uvicorn
- Transformers
- FAISS
- PyTorch

## 安装依赖

### 后端依赖
```bash
py -m pip install -r requirements.txt
```

### 前端依赖
```bash
cd frontend
npm install
```

## 启动项目

### 1. 启动后端服务
在项目根目录下执行：
```bash
py -m uvicorn model_service.app.main:app --host 0.0.0.0 --port 8000 --reload
```

后端服务将运行在：http://localhost:8000

### 2. 启动前端服务
在前端目录下执行：
```bash
cd frontend
npm run dev
```

前端服务将运行在：http://localhost:5173

## 项目结构

```
freshman_qa_mvp/
├── data/                    # 数据文件
│   ├── faiss.index         # FAISS向量索引
│   ├── knowledge.txt       # 知识库文件
│   └── texts.pkl           # 文本数据
├── frontend/               # 前端项目
│   ├── src/
│   │   ├── components/     # Vue组件
│   │   ├── App.vue         # 主应用组件
│   │   ├── main.js         # 入口文件
│   │   └── style.css       # 全局样式
│   ├── vite.config.js      # Vite配置
│   └── package.json        # 前端依赖
├── model_service/          # 后端服务
│   ├── app/
│   │   ├── api/            # API路由
│   │   ├── core/           # 核心功能
│   │   └── main.py         # 后端入口
│   └── config/             # 配置文件
├── requirements.txt        # 后端依赖
└── README.md               # 项目说明
```

## 使用说明

1. 确保后端服务和前端服务都已启动
2. 打开浏览器访问：http://localhost:5173
3. 在聊天界面输入您的问题，如："学校的图书馆开放时间是什么时候？"
4. 系统将基于知识库提供智能回答

## API文档

后端API文档可通过以下地址访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 配置说明

后端配置文件位于：`model_service/config/settings.py`

主要配置项包括：
- 服务器端口
- LLM模型设置
- 向量存储路径
- 知识库路径

## 开发说明

### 前端开发
```bash
cd frontend
npm run dev      # 开发模式
npm run build    # 构建生产版本
```

### 后端开发
```bash
py -m uvicorn model_service.app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 注意事项

1. 确保Python版本为3.8及以上
2. 首次运行时会自动创建向量索引文件
3. 如果遇到模型加载问题，请检查网络连接和模型路径配置
4. 建议在6GB以上内存的环境中运行，以确保模型正常加载
