<script setup>
import { ref, onMounted } from 'vue'
import ChatMessage from './components/ChatMessage.vue'
import ChatInput from './components/ChatInput.vue'
import SettingsPanel from './components/SettingsPanel.vue'

// 聊天历史记录
const chatHistory = ref([
  {
    role: 'assistant',
    content: '你好！我是河北金融学院新生入学智能咨询助手，有什么可以帮助你的吗？',
    timestamp: new Date().toISOString()
  }
])

// 设置选项
const settings = ref({
  // 聊天设置
  useKnowledgeBase: true,
  
  // 语音设置
  enableVoiceRecognition: false,
  enableVoiceSynthesis: false,
  voiceSpeed: 1.0,
  
  // 界面设置
  theme: 'light',
  fontSize: 'medium',
  chatBubbleStyle: 'default',
  
  // 通知设置
  enableNotifications: true,
  enableSoundEffects: true,
  
  // 功能设置
  autoSaveHistory: true,
  showReplySource: true,
  replySpeed: 'normal'
})

// 加载状态
const isLoading = ref(false)

// 设置面板可见性
const showSettings = ref(false)

// 发送消息
const sendMessage = async (text) => {
  // 添加用户消息到聊天历史
  const userMessage = {
    role: 'user',
    content: text,
    timestamp: new Date().toISOString()
  }
  chatHistory.value.push(userMessage)
  
  // 显示加载状态
  isLoading.value = true
  
  try {
    // 调用聊天 API
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        query: text,
        use_knowledge_base: settings.value.useKnowledgeBase,
        history: chatHistory.value.slice(-10).map(msg => ({
          role: msg.role,
          content: msg.content
        }))
      })
    })
    
    if (!response.ok) {
      throw new Error('API 请求失败')
    }
    
    const data = await response.json()
    
    // 添加助手回复到聊天历史
    const assistantMessage = {
      role: 'assistant',
      content: data.answer,
      timestamp: new Date().toISOString()
    }
    chatHistory.value.push(assistantMessage)
    
  } catch (error) {
    console.error('聊天错误:', error)
    
    // 添加错误消息到聊天历史
    const errorMessage = {
      role: 'assistant',
      content: '抱歉，发生了错误，请稍后再试。',
      timestamp: new Date().toISOString()
    }
    chatHistory.value.push(errorMessage)
  } finally {
    // 隐藏加载状态
    isLoading.value = false
    
    // 滚动到底部
    scrollToBottom()
  }
}

// 滚动到底部
const scrollToBottom = () => {
  const chatContainer = document.querySelector('.chat-container')
  if (chatContainer) {
    // 使用平滑滚动
    chatContainer.scrollTo({
      top: chatContainer.scrollHeight,
      behavior: 'smooth'
    })
  }
}

// 切换设置面板
const toggleSettings = () => {
  showSettings.value = !showSettings.value
}

// 清除聊天历史
const clearChatHistory = () => {
  chatHistory.value = [
    {
      role: 'assistant',
      content: '你好！我是河北金融学院新生入学智能咨询助手，有什么可以帮助你的吗？',
      timestamp: new Date().toISOString()
    }
  ]
}

// 组件挂载后滚动到底部
onMounted(() => {
  scrollToBottom()
})
</script>

<template>
  <div class="app-container">
    <!-- 顶部导航栏 -->
    <header class="header">
      <div class="header-left">
        <div>
          <div class="app-title"></div>
          <h2 class="app-subtitle">新生入学智能咨询系统</h2>
        </div>
      </div>
      <div class="header-right">
        <button @click="toggleSettings" class="settings-btn" title="设置">
          ⚙️
        </button>
      </div>
    </header>
    
    <!-- 主内容区 -->
    <main class="main-content">
      <!-- 聊天容器 -->
      <div class="chat-container">
        <ChatMessage
          v-for="(message, index) in chatHistory"
          :key="index"
          :message="message"
        />
        
        <!-- 加载指示器 -->
        <div v-if="isLoading" class="loading-indicator">
          <div class="loading-dots">
            <span></span>
            <span></span>
            <span></span>
          </div>
          <span>正在思考...</span>
        </div>
      </div>
      
      <!-- 设置面板 -->
      <div v-if="showSettings" class="settings-overlay" @click="toggleSettings"></div>
      <div v-if="showSettings" class="settings-panel-container">
        <SettingsPanel
          v-model:settings="settings"
          @clear-history="clearChatHistory"
          @close="toggleSettings"
        />
      </div>
    </main>
    
    <!-- 输入区域 -->
    <div class="input-container">
      <ChatInput @send-message="sendMessage" />
    </div>
  </div>
</template>

<style>
/* 全局样式重置 */
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', 'Helvetica Neue', sans-serif;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: #333;
  min-height: 100vh;
}

/* 主应用容器 */
.app-container {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background-color: #fff;
  box-shadow: 0 0 30px rgba(0, 0, 0, 0.15);
  border-radius: 0 0 16px 16px;
  overflow: hidden;
}

/* 移动端默认全屏 */
@media (max-width: 1023px) {
  .app-container {
    max-width: 100%;
    margin: 0;
  }
}

/* 顶部导航栏 */
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 20px 28px;
  background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
  color: white;
  box-shadow: 0 4px 12px rgba(26, 115, 232, 0.3);
}

.header-left {
  display: flex;
  align-items: center;
  gap: 16px;
}

.app-logo {
  width: 60px;
  height: 60px;
  border-radius: 8px;
  box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
  background-color: white;
  padding: 4px;
}

.app-title {
  background-image: url(./assets/logo2.png);
  background-size: contain;
  background-repeat: no-repeat;
  padding-left: 70px;
  height: 36px;
  line-height: 36px;
}

.app-subtitle {
  font-size: 16px;
  font-weight: 500;
  margin: 4px 0 0 0;
  color: #e3f2fd;
  opacity: 0.9;
}

.settings-btn {
  background: rgba(255, 255, 255, 0.2);
  border: 2px solid rgba(255, 255, 255, 0.3);
  color: white;
  font-size: 24px;
  cursor: pointer;
  padding: 10px;
  border-radius: 50%;
  transition: all 0.3s ease;
  backdrop-filter: blur(10px);
}

.settings-btn:hover {
  background: rgba(255, 255, 255, 0.3);
  transform: rotate(15deg) scale(1.1);
  box-shadow: 0 4px 12px rgba(255, 255, 255, 0.2);
}

/* 主内容区 */
.main-content {
  flex: 1;
  display: flex;
  position: relative;
  overflow: hidden;
}

/* 聊天容器 */
.chat-container {
  flex: 1;
  padding: 24px;
  overflow-y: auto;
  background: linear-gradient(180deg, #ffffff 0%, #f8f9ff 100%);
}

/* 自定义滚动条 */
.chat-container::-webkit-scrollbar {
  width: 8px;
}

.chat-container::-webkit-scrollbar-track {
  background: rgba(0, 0, 0, 0.05);
  border-radius: 4px;
}

.chat-container::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, #c1c1c1 0%, #a8a8a8 100%);
  border-radius: 4px;
}

.chat-container::-webkit-scrollbar-thumb:hover {
  background: linear-gradient(180deg, #a8a8a8 0%, #8e8e8e 100%);
}

/* 加载指示器 */
.loading-indicator {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 16px;
  padding: 20px;
  margin-bottom: 20px;
  color: #666;
  background: rgba(255, 255, 255, 0.8);
  border-radius: 16px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05);
  backdrop-filter: blur(10px);
}

.loading-dots {
  display: flex;
  gap: 6px;
}

.loading-dots span {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  animation: loading 1.4s infinite ease-in-out both;
  box-shadow: 0 2px 4px rgba(102, 126, 234, 0.3);
}

.loading-dots span:nth-child(1) {
  animation-delay: -0.32s;
}

.loading-dots span:nth-child(2) {
  animation-delay: -0.16s;
}

@keyframes loading {
  0%, 80%, 100% {
    transform: scale(0.6);
    opacity: 0.6;
  }
  40% {
    transform: scale(1);
    opacity: 1;
  }
}

/* 输入容器 */
.input-container {
  border-top: 1px solid #e8eaed;
  background-color: #fff;
  box-shadow: 0 -2px 12px rgba(0, 0, 0, 0.05);
}

/* 设置面板 */
.settings-overlay {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: rgba(0, 0, 0, 0.5);
  z-index: 10;
  backdrop-filter: blur(4px);
}

.settings-panel-container {
  position: absolute;
  top: 0;
  right: 0;
  bottom: 0;
  width: 380px;
  max-width: 100%;
  background: linear-gradient(180deg, #ffffff 0%, #f8f9ff 100%);
  z-index: 20;
  overflow-y: auto;
  box-shadow: -4px 0 20px rgba(0, 0, 0, 0.1);
}

/* 响应式设计 */
/* 大屏设备 */
@media (min-width: 1024px) {
  .app-container {
    max-width: 1200px;
    margin: 20px auto;
    border-radius: 16px;
    height: calc(100vh - 40px);
    box-shadow: 0 0 40px rgba(0, 0, 0, 0.15);
  }
  
  .main-content {
    padding: 0 40px;
  }
  
  .chat-container {
    max-width: 800px;
    margin: 0 auto;
    padding: 32px 0;
  }
  
  .input-container {
    max-width: 800px;
    margin: 0 auto;
    width: 100%;
    border-top: 1px solid #e8eaed;
    border-radius: 0 0 16px 16px;
  }
}

/* 平板设备 */
@media (max-width: 1023px) and (min-width: 768px) {
  .app-container {
    max-width: 100%;
    border-radius: 0;
    height: 100vh;
  }
  
  .header {
    padding: 18px 24px;
  }
  
  .app-logo {
    width: 50px;
    height: 50px;
  }
  
  .app-title {
    font-size: 20px;
  }
  
  .app-subtitle {
    font-size: 14px;
  }
  
  .chat-container {
    padding: 20px;
  }
}

/* 小屏平板和手机 */
@media (max-width: 767px) and (min-width: 480px) {
  .app-container {
    height: 100vh;
    max-width: 100%;
    border-radius: 0;
  }
  
  .header {
    padding: 16px 20px;
  }
  
  .app-logo {
    width: 45px;
    height: 45px;
  }
  
  .app-title {
    font-size: 18px;
  }
  
  .app-subtitle {
    font-size: 12px;
  }
  
  .chat-container {
    padding: 16px;
  }
  
  .settings-panel-container {
    width: 100%;
  }
}

/* 小屏手机 */
@media (max-width: 479px) {
  .app-container {
    height: 100vh;
    max-width: 100%;
    border-radius: 0;
  }
  
  .header {
    padding: 14px 16px;
  }
  
  .header-left {
    gap: 10px;
  }
  
  .app-logo {
    width: 40px;
    height: 40px;
  }
  
  .app-title {
    font-size: 16px;
  }
  
  .app-subtitle {
    font-size: 10px;
  }
  
  .settings-btn {
    font-size: 20px;
    padding: 8px;
  }
  
  .chat-container {
    padding: 12px;
  }
  
  .settings-panel-container {
    width: 100%;
  }
}
</style>
