<script setup>
import { ref } from 'vue'

const props = defineProps({
  enableVoiceRecognition: {
    type: Boolean,
    default: false
  }
})

const emit = defineEmits(['send-message'])

const messageText = ref('')
const isRecording = ref(false)
const recognition = ref(null)
const isSpeechSupported = ref('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)

const sendMessage = () => {
  if (messageText.value.trim()) {
    emit('send-message', messageText.value.trim())
    messageText.value = ''
  }
}

const initRecognition = () => {
  if (!isSpeechSupported.value) {
    alert('您的浏览器不支持语音识别功能，请使用Chrome或Edge浏览器。')
    return null
  }
  
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
  const recognitionInstance = new SpeechRecognition()
  
  // 配置语音识别
  recognitionInstance.continuous = false
  recognitionInstance.interimResults = true
  recognitionInstance.lang = 'zh-CN'
  
  // 处理语音识别结果
  recognitionInstance.onresult = (event) => {
    let transcript = ''
    for (let i = event.resultIndex; i < event.results.length; i++) {
      transcript += event.results[i][0].transcript
    }
    messageText.value = transcript
  }
  
  // 处理语音识别结束
  recognitionInstance.onend = () => {
    isRecording.value = false
  }
  
  // 处理语音识别错误
  recognitionInstance.onerror = (event) => {
    console.error('语音识别错误:', event.error)
    isRecording.value = false
    alert('语音识别出错，请重试。')
  }
  
  return recognitionInstance
}

const toggleRecording = () => {
  if (!isRecording.value) {
    // 开始录音
    if (!recognition.value) {
      recognition.value = initRecognition()
      if (!recognition.value) return
    }
    
    isRecording.value = true
    recognition.value.start()
  } else {
    // 停止录音
    if (recognition.value) {
      recognition.value.stop()
    }
    isRecording.value = false
  }
}

const handleKeyPress = (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault()
    sendMessage()
  }
}
</script>

<template>
  <div class="chat-input-container">
    <div class="input-wrapper">
      <textarea
        v-model="messageText"
        @keypress="handleKeyPress"
        placeholder="输入消息..."
        rows="1"
        class="message-input"
        :style="{ paddingRight: enableVoiceRecognition ? '56px' : '20px' }"
      ></textarea>
      <button
        v-if="enableVoiceRecognition"
        @click="toggleRecording"
        class="voice-btn"
        :class="{ recording: isRecording }"
        title="语音输入"
      >
        {{ isRecording ? '⏹️' : '🎤' }}
      </button>
    </div>
    <button
      @click="sendMessage"
      class="send-btn"
      :disabled="!messageText.trim()"
      title="发送消息"
    >
      发送
    </button>
  </div>
</template>

<style scoped>
.chat-input-container {
  display: flex;
  gap: 12px;
  align-items: flex-end;
  padding: 20px;
  background-color: var(--bg-primary, #fff);
  border-top: 1px solid var(--border-color, #e8eaed);
  box-shadow: 0 -2px 10px var(--shadow-color, rgba(0, 0, 0, 0.05));
  transition: background-color 0.3s, border-color 0.3s;
}

.input-wrapper {
  flex: 1;
  position: relative;
  display: flex;
  align-items: flex-end;
  width: 100%;
}

.message-input {
  flex: 1;
  padding: 14px 56px 14px 20px;
  border: 2px solid var(--border-color, #e8eaed);
  border-radius: 28px;
  resize: none;
  font-size: 16px;
  line-height: 1.5;
  min-height: 48px;
  max-height: 140px;
  overflow-y: auto;
  background-color: var(--bg-input, #f8f9fa);
  transition: all 0.3s ease;
  font-family: inherit;
  color: var(--text-primary, #333);
}

.message-input:focus {
  outline: none;
  border-color: #2196f3;
  background-color: var(--bg-primary, #fff);
  box-shadow: 0 0 0 3px rgba(33, 150, 243, 0.1);
  transform: translateY(-1px);
}

.message-input::placeholder {
  color: var(--text-muted, #9aa0a6);
  font-style: italic;
}

.voice-btn {
  position: absolute;
  right: 10px;
  bottom: 10px;
  width: 40px;
  height: 40px;
  border: none;
  border-radius: 50%;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  font-size: 20px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.3s ease;
  box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
}

.voice-btn:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.voice-btn:active {
  transform: translateY(0);
}

.voice-btn.recording {
  background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
  box-shadow: 0 4px 12px rgba(255, 65, 108, 0.4);
  animation: pulse 1.2s infinite;
}

.send-btn {
  padding: 14px 28px;
  background: linear-gradient(135deg, #2196f3 0%, #1976d2 100%);
  color: white;
  border: none;
  border-radius: 28px;
  font-size: 16px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.3s ease;
  white-space: nowrap;
  box-shadow: 0 2px 8px rgba(33, 150, 243, 0.3);
  min-height: 48px;
}

.send-btn:hover:not(:disabled) {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(33, 150, 243, 0.4);
}

.send-btn:active:not(:disabled) {
  transform: translateY(0);
}

.send-btn:disabled {
  background: linear-gradient(135deg, #bdbdbd 0%, #9e9e9e 100%);
  cursor: not-allowed;
  transform: none;
  box-shadow: none;
  opacity: 0.7;
}

/* 自定义滚动条 */
.message-input::-webkit-scrollbar {
  width: 6px;
}

.message-input::-webkit-scrollbar-track {
  background: #f1f1f1;
  border-radius: 3px;
}

.message-input::-webkit-scrollbar-thumb {
  background: #c1c1c1;
  border-radius: 3px;
}

.message-input::-webkit-scrollbar-thumb:hover {
  background: #a8a8a8;
}

@keyframes pulse {
  0% {
    transform: scale(1);
    box-shadow: 0 4px 12px rgba(255, 65, 108, 0.4);
  }
  50% {
    transform: scale(1.1);
    box-shadow: 0 6px 16px rgba(255, 65, 108, 0.6);
  }
  100% {
    transform: scale(1);
    box-shadow: 0 4px 12px rgba(255, 65, 108, 0.4);
  }
}

/* 响应式设计 */
/* 平板设备 */
@media (max-width: 1023px) and (min-width: 768px) {
  .chat-input-container {
    padding: 16px 20px;
    gap: 10px;
  }
  
  .message-input {
    padding: 12px 52px 12px 18px;
    font-size: 15px;
  }
  
  .voice-btn {
    width: 36px;
    height: 36px;
    font-size: 18px;
  }
  
  .send-btn {
    padding: 12px 24px;
    font-size: 15px;
    min-height: 44px;
  }
}

/* 小屏平板和手机 */
@media (max-width: 767px) and (min-width: 480px) {
  .chat-input-container {
    padding: 12px 16px;
    gap: 8px;
  }
  
  .message-input {
    padding: 10px 48px 10px 16px;
    font-size: 14px;
    min-height: 44px;
  }
  
  .voice-btn {
    width: 34px;
    height: 34px;
    font-size: 17px;
  }
  
  .send-btn {
    padding: 10px 20px;
    font-size: 14px;
    min-height: 44px;
  }
}

/* 小屏手机 */
@media (max-width: 479px) {
  .chat-input-container {
    padding: 10px 12px;
    gap: 6px;
    flex-direction: column;
    align-items: stretch;
  }
  
  .input-wrapper {
    margin-bottom: 6px;
  }
  
  .message-input {
    padding: 10px 44px 10px 14px;
    font-size: 14px;
    min-height: 42px;
  }
  
  .voice-btn {
    width: 32px;
    height: 32px;
    font-size: 16px;
    right: 8px;
    bottom: 8px;
  }
  
  .send-btn {
    padding: 10px 20px;
    font-size: 14px;
    min-height: 42px;
    width: 100%;
  }
}
</style>