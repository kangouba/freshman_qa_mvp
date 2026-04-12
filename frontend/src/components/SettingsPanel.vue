<script setup>
import { ref, watch } from 'vue'

const props = defineProps({
  settings: {
    type: Object,
    default: () => ({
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
  }
})

const emit = defineEmits(['update:settings', 'clear-history'])

const localSettings = ref({ ...props.settings })

watch(localSettings, (newSettings) => {
  emit('update:settings', { ...newSettings })
}, { deep: true })

const toggleSetting = (key) => {
  localSettings.value[key] = !localSettings.value[key]
}

const updateVoiceSpeed = (value) => {
  localSettings.value.voiceSpeed = parseFloat(value)
}

const clearChatHistory = () => {
  if (confirm('确定要清除所有聊天历史吗？此操作不可恢复。')) {
    emit('clear-history')
  }
}

const updateTheme = (theme) => {
  localSettings.value.theme = theme
  // 应用主题
  document.body.setAttribute('data-theme', theme)
}

const updateFontSize = (size) => {
  localSettings.value.fontSize = size
  // 应用字体大小
  document.body.setAttribute('data-font-size', size)
}

const updateChatBubbleStyle = (style) => {
  localSettings.value.chatBubbleStyle = style
  // 应用聊天气泡样式
  document.body.setAttribute('data-chat-style', style)
}

const updateReplySpeed = (speed) => {
  localSettings.value.replySpeed = speed
}

// === 知识库文件上传 ===
const fileInput = ref(null)
const uploadStatus = ref('')  // '', 'uploading', 'success', 'error'
const uploadMessage = ref('')

const triggerFileSelect = () => {
  fileInput.value?.click()
}

const handleFileUpload = async (event) => {
  const file = event.target.files?.[0]
  if (!file) return

  // 校验文件类型
  if (!file.name.toLowerCase().endsWith('.txt')) {
    uploadStatus.value = 'error'
    uploadMessage.value = '仅支持 .txt 格式文件'
    resetFileInput()
    return
  }

  // 校验文件大小（限制 2MB）
  if (file.size > 2 * 1024 * 1024) {
    uploadStatus.value = 'error'
    uploadMessage.value = '文件大小不能超过 2MB'
    resetFileInput()
    return
  }

  uploadStatus.value = 'uploading'
  uploadMessage.value = '正在导入...'

  try {
    const formData = new FormData()
    formData.append('file', file)

    const response = await fetch('/api/knowledge/import', {
      method: 'POST',
      body: formData
    })

    if (!response.ok) {
      const err = await response.json().catch(() => ({}))
      throw new Error(err.detail || '导入失败')
    }

    const data = await response.json()
    uploadStatus.value = 'success'
    uploadMessage.value = data.message || '导入成功'
  } catch (error) {
    uploadStatus.value = 'error'
    uploadMessage.value = error.message || '导入失败，请稍后重试'
  } finally {
    resetFileInput()
    // 5秒后自动清除提示
    setTimeout(() => {
      uploadStatus.value = ''
      uploadMessage.value = ''
    }, 5000)
  }
}

const resetFileInput = () => {
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}
</script>

<template>
  <div class="settings-panel">
    <div class="settings-header">
      <h3 class="settings-title">设置</h3>
      <button class="close-btn" @click="$emit('close')">×</button>
    </div>
    
    <!-- 聊天设置 -->
    <div class="settings-section">
      <h4 class="section-title">聊天设置</h4>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>使用知识库</span>
          <span class="setting-description">从知识库获取更准确的信息</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.useKnowledgeBase"
            @change="toggleSetting('useKnowledgeBase')"
          >
          <span class="slider"></span>
        </label>
      </div>
      
      <div class="setting-item with-options">
        <div class="setting-label">
          <span>回复速度</span>
          <span class="setting-description">调整回复生成速度</span>
        </div>
        <div class="option-group">
          <button 
            class="option-btn" 
            :class="{ active: localSettings.replySpeed === 'fast' }"
            @click="updateReplySpeed('fast')"
          >
            快速
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.replySpeed === 'normal' }"
            @click="updateReplySpeed('normal')"
          >
            正常
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.replySpeed === 'detailed' }"
            @click="updateReplySpeed('detailed')"
          >
            详细
          </button>
        </div>
      </div>
    </div>
    
    <!-- 语音设置 -->
    <div class="settings-section">
      <h4 class="section-title">语音设置</h4>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>语音识别</span>
          <span class="setting-description">通过语音输入消息</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.enableVoiceRecognition"
            @change="toggleSetting('enableVoiceRecognition')"
          >
          <span class="slider"></span>
        </label>
      </div>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>语音合成</span>
          <span class="setting-description">将回复转换为语音</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.enableVoiceSynthesis"
            @change="toggleSetting('enableVoiceSynthesis')"
          >
          <span class="slider"></span>
        </label>
      </div>
      
      <div class="setting-item with-slider">
        <div class="setting-label">
          <span>语音速度</span>
          <span class="setting-value">{{ localSettings.voiceSpeed.toFixed(1) }}x</span>
        </div>
        <input
          type="range"
          min="0.5"
          max="2"
          step="0.1"
          v-model="localSettings.voiceSpeed"
          @input="updateVoiceSpeed(localSettings.voiceSpeed)"
          class="speed-slider"
        >
      </div>
    </div>
    
    <!-- 界面设置 -->
    <div class="settings-section">
      <h4 class="section-title">界面设置</h4>
      
      <div class="setting-item with-options">
        <div class="setting-label">
          <span>主题</span>
          <span class="setting-description">选择界面主题</span>
        </div>
        <div class="option-group">
          <button 
            class="option-btn" 
            :class="{ active: localSettings.theme === 'light' }"
            @click="updateTheme('light')"
          >
            浅色
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.theme === 'dark' }"
            @click="updateTheme('dark')"
          >
            深色
          </button>
        </div>
      </div>
      
      <div class="setting-item with-options">
        <div class="setting-label">
          <span>字体大小</span>
          <span class="setting-description">调整聊天字体大小</span>
        </div>
        <div class="option-group">
          <button 
            class="option-btn" 
            :class="{ active: localSettings.fontSize === 'small' }"
            @click="updateFontSize('small')"
          >
            小
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.fontSize === 'medium' }"
            @click="updateFontSize('medium')"
          >
            中
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.fontSize === 'large' }"
            @click="updateFontSize('large')"
          >
            大
          </button>
        </div>
      </div>
      
      <div class="setting-item with-options">
        <div class="setting-label">
          <span>聊天气泡样式</span>
          <span class="setting-description">选择聊天气泡风格</span>
        </div>
        <div class="option-group">
          <button 
            class="option-btn" 
            :class="{ active: localSettings.chatBubbleStyle === 'default' }"
            @click="updateChatBubbleStyle('default')"
          >
            默认
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.chatBubbleStyle === 'rounded' }"
            @click="updateChatBubbleStyle('rounded')"
          >
            圆角
          </button>
          <button 
            class="option-btn" 
            :class="{ active: localSettings.chatBubbleStyle === 'flat' }"
            @click="updateChatBubbleStyle('flat')"
          >
            扁平
          </button>
        </div>
      </div>
    </div>
    
    <!-- 通知设置 -->
    <div class="settings-section">
      <h4 class="section-title">通知设置</h4>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>启用通知</span>
          <span class="setting-description">接收新消息通知</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.enableNotifications"
            @change="toggleSetting('enableNotifications')"
          >
          <span class="slider"></span>
        </label>
      </div>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>启用音效</span>
          <span class="setting-description">消息发送和接收时的音效</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.enableSoundEffects"
            @change="toggleSetting('enableSoundEffects')"
          >
          <span class="slider"></span>
        </label>
      </div>
    </div>
    
    <!-- 功能设置 -->
    <div class="settings-section">
      <h4 class="section-title">功能设置</h4>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>自动保存历史</span>
          <span class="setting-description">自动保存聊天历史记录</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.autoSaveHistory"
            @change="toggleSetting('autoSaveHistory')"
          >
          <span class="slider"></span>
        </label>
      </div>
      
      <div class="setting-item">
        <div class="setting-label">
          <span>显示回复来源</span>
          <span class="setting-description">显示回复信息的来源</span>
        </div>
        <label class="toggle-switch">
          <input
            type="checkbox"
            v-model="localSettings.showReplySource"
            @change="toggleSetting('showReplySource')"
          >
          <span class="slider"></span>
        </label>
      </div>
    </div>
    
    <!-- 知识库管理 -->
    <div class="settings-section">
      <h4 class="section-title">知识库管理</h4>

      <div class="setting-item with-options">
        <div class="setting-label">
          <span>导入知识库</span>
          <span class="setting-description">上传 .txt 文件扩充知识库（条目间用空行分隔）</span>
        </div>
        <div class="upload-area">
          <input
            ref="fileInput"
            type="file"
            accept=".txt"
            class="file-input-hidden"
            @change="handleFileUpload"
          />
          <button
            class="action-btn upload"
            :disabled="uploadStatus === 'uploading'"
            @click="triggerFileSelect"
          >
            <span v-if="uploadStatus === 'uploading'">导入中...</span>
            <span v-else>📄 选择 TXT 文件上传</span>
          </button>
          <div v-if="uploadMessage" class="upload-feedback" :class="uploadStatus">
            {{ uploadMessage }}
          </div>
        </div>
      </div>
    </div>

    <!-- 系统设置 -->
    <div class="settings-section">
      <h4 class="section-title">系统设置</h4>
      
      <button class="action-btn danger" @click="clearChatHistory">
        清除聊天历史
      </button>
    </div>
  </div>
</template>

<style scoped>
.settings-panel {
  background-color: var(--settings-bg, #fff);
  border-radius: 8px 0 0 8px;
  box-shadow: -4px 0 20px var(--shadow-color, rgba(0, 0, 0, 0.1));
  height: 100%;
  overflow-y: auto;
  width: 100%;
  max-width: 400px;
  display: flex;
  flex-direction: column;
  transition: background-color 0.3s;
}

/* 设置面板头部 */
.settings-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 20px 24px;
  border-bottom: 1px solid var(--border-color, #e0e0e0);
  background-color: var(--settings-header-bg, #f8f9fa);
  transition: background-color 0.3s, border-color 0.3s;
}

.settings-title {
  margin: 0;
  font-size: 20px;
  color: var(--text-primary, #333);
  font-weight: 600;
}

.close-btn {
  background: none;
  border: none;
  font-size: 24px;
  color: var(--text-secondary, #666);
  cursor: pointer;
  padding: 0;
  width: 30px;
  height: 30px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  transition: all 0.3s ease;
}

.close-btn:hover {
  background-color: var(--bg-secondary, #e9ecef);
  color: var(--text-primary, #333);
}

/* 设置内容 */
.settings-panel > *:not(.settings-header) {
  padding: 0 24px 24px;
}

.settings-section {
  margin-top: 24px;
}

.section-title {
  margin: 0 0 16px 0;
  font-size: 16px;
  color: var(--text-secondary, #555);
  font-weight: 600;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border-light, #f0f0f0);
  transition: color 0.3s, border-color 0.3s;
}

.setting-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
  padding: 8px 0;
}

.setting-item.with-slider {
  flex-direction: column;
  align-items: stretch;
}

.setting-item.with-options {
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
}

.setting-label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}

.setting-label span:first-child {
  font-size: 14px;
  color: var(--text-primary, #333);
  font-weight: 500;
}

.setting-description {
  font-size: 12px;
  color: var(--text-secondary, #666);
}

.setting-value {
  font-size: 12px;
  color: #007bff;
  font-weight: 600;
}

/* 选项组 */
.option-group {
  display: flex;
  gap: 8px;
  margin-top: 4px;
}

.option-btn {
  flex: 1;
  padding: 8px 12px;
  border: 1px solid var(--border-color, #ddd);
  border-radius: 6px;
  background-color: var(--bg-primary, #fff);
  color: var(--text-primary, #333);
  font-size: 13px;
  cursor: pointer;
  transition: all 0.3s ease;
}

.option-btn:hover {
  border-color: #007bff;
  background-color: #f8f9ff;
}

.option-btn.active {
  background-color: #007bff;
  color: white;
  border-color: #007bff;
}

/* 操作按钮 */
.action-btn {
  width: 100%;
  padding: 12px;
  border: none;
  border-radius: 6px;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.3s ease;
  margin-top: 8px;
}

.action-btn.danger {
  background-color: #dc3545;
  color: white;
}

.action-btn.danger:hover {
  background-color: #c82333;
  box-shadow: 0 2px 8px rgba(220, 53, 69, 0.3);
}

/* Toggle Switch */
.toggle-switch {
  position: relative;
  display: inline-block;
  width: 56px;
  height: 30px;
}

.toggle-switch input {
  opacity: 0;
  width: 0;
  height: 0;
}

.slider {
  position: absolute;
  cursor: pointer;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: #ccc;
  transition: .4s;
  border-radius: 30px;
}

.slider:before {
  position: absolute;
  content: "";
  height: 22px;
  width: 22px;
  left: 4px;
  bottom: 4px;
  background-color: white;
  transition: .4s;
  border-radius: 50%;
}

input:checked + .slider {
  background-color: #007bff;
}

input:focus + .slider {
  box-shadow: 0 0 1px #007bff;
}

input:checked + .slider:before {
  transform: translateX(26px);
}

/* Speed Slider */
.speed-slider {
  width: 100%;
  margin-top: 8px;
  height: 6px;
  border-radius: 3px;
  background: #ddd;
  outline: none;
  -webkit-appearance: none;
}

.speed-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #007bff;
  cursor: pointer;
  box-shadow: 0 2px 4px rgba(0, 123, 255, 0.3);
  transition: all 0.3s ease;
}

.speed-slider::-webkit-slider-thumb:hover {
  transform: scale(1.1);
  box-shadow: 0 3px 6px rgba(0, 123, 255, 0.4);
}

/* 文件上传区域 */
.upload-area {
  margin-top: 8px;
}

.file-input-hidden {
  display: none;
}

.action-btn.upload {
  background-color: #007bff;
  color: white;
}

.action-btn.upload:hover:not(:disabled) {
  background-color: #0056b3;
  box-shadow: 0 2px 8px rgba(0, 123, 255, 0.3);
}

.action-btn.upload:disabled {
  background-color: #6c757d;
  cursor: not-allowed;
  opacity: 0.7;
}

.upload-feedback {
  margin-top: 8px;
  padding: 8px 12px;
  border-radius: 6px;
  font-size: 13px;
  text-align: center;
}

.upload-feedback.success {
  background-color: #d4edda;
  color: #155724;
  border: 1px solid #c3e6cb;
}

.upload-feedback.error {
  background-color: #f8d7da;
  color: #721c24;
  border: 1px solid #f5c6cb;
}

.upload-feedback.uploading {
  background-color: #d1ecf1;
  color: #0c5460;
  border: 1px solid #bee5eb;
}

.speed-slider::-moz-range-thumb {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #007bff;
  cursor: pointer;
  border: none;
  box-shadow: 0 2px 4px rgba(0, 123, 255, 0.3);
}

/* 滚动条样式 */
.settings-panel::-webkit-scrollbar {
  width: 6px;
}

.settings-panel::-webkit-scrollbar-track {
  background: #f1f1f1;
}

.settings-panel::-webkit-scrollbar-thumb {
  background: #c1c1c1;
  border-radius: 3px;
}

.settings-panel::-webkit-scrollbar-thumb:hover {
  background: #a8a8a8;
}

/* 响应式设计 */
@media (max-width: 767px) {
  .settings-panel {
    max-width: 100%;
    border-radius: 0;
  }
  
  .settings-header {
    padding: 16px 20px;
  }
  
  .settings-panel > *:not(.settings-header) {
    padding: 0 20px 20px;
  }
  
  .settings-section {
    margin-top: 20px;
  }
  
  .setting-item {
    margin-bottom: 14px;
  }
}
</style>