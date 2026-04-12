<script setup>
import { ref } from 'vue'

const props = defineProps({
  message: {
    type: Object,
    required: true
  },
  showSource: {
    type: Boolean,
    default: false
  },
  enableVoiceSynthesis: {
    type: Boolean,
    default: false
  },
  voiceSpeed: {
    type: Number,
    default: 1.0
  }
})

const isSpeaking = ref(false)

const speakMessage = () => {
  if (!('speechSynthesis' in window)) {
    alert('您的浏览器不支持语音合成功能')
    return
  }
  if (isSpeaking.value) {
    window.speechSynthesis.cancel()
    isSpeaking.value = false
    return
  }
  const utterance = new SpeechSynthesisUtterance(props.message.content)
  utterance.lang = 'zh-CN'
  utterance.rate = props.voiceSpeed
  utterance.onend = () => { isSpeaking.value = false }
  utterance.onerror = () => { isSpeaking.value = false }
  isSpeaking.value = true
  window.speechSynthesis.speak(utterance)
}

const sourceLabel = (source) => {
  const map = { 'knowledge_base': '知识库', 'llm_only': 'AI生成', 'fallback': '默认回复' }
  return map[source] || source
}
</script>

<template>
  <div class="message" :class="message.role">
    <div class="avatar">
      {{ message.role === 'user' ? '👤' : '🤖' }}
    </div>
    <div class="content">
      <div class="message-bubble">
        {{ message.content }}
      </div>
      <div class="message-meta">
        <span class="time">
          {{ new Date(message.timestamp).toLocaleTimeString() }}
        </span>
        <span v-if="showSource && message.role === 'assistant' && message.source" class="source-tag" :class="message.source">
          {{ sourceLabel(message.source) }}
          <span v-if="message.confidence" class="confidence">{{ Math.round(message.confidence * 100) }}%</span>
        </span>
        <button
          v-if="enableVoiceSynthesis && message.role === 'assistant'"
          class="tts-btn"
          :class="{ speaking: isSpeaking }"
          @click="speakMessage"
          :title="isSpeaking ? '停止朗读' : '朗读'"
        >
          {{ isSpeaking ? '⏹️' : '🔊' }}
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.message {
  display: flex;
  margin-bottom: 16px;
  align-items: flex-start;
  animation: messageSlideIn 0.3s ease-out;
}

.message.user {
  flex-direction: row-reverse;
}

.avatar {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 22px;
  margin: 0 12px;
  background-color: var(--bg-secondary, #f0f2f5);
  box-shadow: 0 2px 4px var(--shadow-color, rgba(0,0,0,0.1));
  transition: transform 0.2s, background-color 0.3s;
}

.avatar:hover {
  transform: scale(1.05);
}

.message.user .avatar {
  background-color: #e3f2fd;
}

.content {
  max-width: 75%;
  display: flex;
  flex-direction: column;
}

.message-bubble {
  padding: 14px 18px;
  border-radius: 20px;
  word-wrap: break-word;
  line-height: 1.5;
  box-shadow: 0 2px 8px var(--shadow-color, rgba(0,0,0,0.15));
  position: relative;
  transition: transform 0.2s, box-shadow 0.2s, background 0.3s, color 0.3s;
  white-space: pre-wrap;
}

.message-bubble:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px var(--shadow-color, rgba(0,0,0,0.2));
}

.message.user .message-bubble {
  background: linear-gradient(135deg, #007bff, #0056b3);
  color: white;
  border-bottom-right-radius: 6px;
}

.message.assistant .message-bubble {
  background: var(--bubble-assistant-bg, linear-gradient(135deg, #ffffff, #f8f9fa));
  color: var(--bubble-assistant-color, #333);
  border-bottom-left-radius: 6px;
  border: var(--bubble-assistant-border, 1px solid #e9ecef);
}

/* 聊天气泡样式: 圆角 */
:global(body[data-chat-style="rounded"]) .message-bubble {
  border-radius: 28px;
}
:global(body[data-chat-style="rounded"]) .message.user .message-bubble {
  border-bottom-right-radius: 8px;
}
:global(body[data-chat-style="rounded"]) .message.assistant .message-bubble {
  border-bottom-left-radius: 8px;
}

/* 聊天气泡样式: 扁平 */
:global(body[data-chat-style="flat"]) .message-bubble {
  border-radius: 4px;
  box-shadow: none;
  border: 1px solid var(--border-color, #e8eaed);
}
:global(body[data-chat-style="flat"]) .message.user .message-bubble {
  background: #007bff;
  border-bottom-right-radius: 0;
}
:global(body[data-chat-style="flat"]) .message.assistant .message-bubble {
  background: var(--bg-secondary, #f8f9fa);
  border-bottom-left-radius: 0;
}

/* 消息元信息 */
.message-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 6px;
}

.time {
  font-size: 11px;
  color: var(--text-muted, #888);
  opacity: 0.8;
  font-weight: 300;
}

.message.user .message-meta {
  flex-direction: row-reverse;
}

.message.user .time {
  color: var(--text-muted, rgba(255, 255, 255, 0.7));
}

/* 来源标签 */
.source-tag {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 10px;
  font-weight: 500;
  white-space: nowrap;
}

.source-tag.knowledge_base {
  background-color: #e8f5e9;
  color: #2e7d32;
}

.source-tag.llm_only {
  background-color: #e3f2fd;
  color: #1565c0;
}

.source-tag.fallback {
  background-color: #fff3e0;
  color: #e65100;
}

.confidence {
  font-weight: 600;
  opacity: 0.8;
}

/* TTS 按钮 */
.tts-btn {
  background: none;
  border: none;
  font-size: 14px;
  cursor: pointer;
  padding: 2px 4px;
  border-radius: 4px;
  opacity: 0.6;
  transition: opacity 0.2s, transform 0.2s;
  line-height: 1;
}

.tts-btn:hover {
  opacity: 1;
  transform: scale(1.15);
}

.tts-btn.speaking {
  opacity: 1;
  animation: pulse-tts 1s infinite;
}

@keyframes pulse-tts {
  0%, 100% { transform: scale(1); }
  50% { transform: scale(1.2); }
}

/* 动画效果 */
@keyframes messageSlideIn {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* 深色模式来源标签 */
:global(body[data-theme="dark"]) .source-tag.knowledge_base {
  background-color: #1b5e20;
  color: #a5d6a7;
}
:global(body[data-theme="dark"]) .source-tag.llm_only {
  background-color: #0d47a1;
  color: #90caf9;
}
:global(body[data-theme="dark"]) .source-tag.fallback {
  background-color: #bf360c;
  color: #ffcc80;
}
:global(body[data-theme="dark"]) .message.user .avatar {
  background-color: #1a237e;
}

/* 响应式设计 */
@media (min-width: 1024px) {
  .content { max-width: 70%; }
  .avatar { width: 48px; height: 48px; font-size: 24px; margin: 0 16px; }
  .message-bubble { padding: 16px 20px; font-size: 16px; }
  .time { font-size: 12px; }
}

@media (max-width: 1023px) and (min-width: 768px) {
  .content { max-width: 80%; }
  .avatar { width: 40px; height: 40px; font-size: 20px; margin: 0 10px; }
  .message-bubble { padding: 12px 16px; }
}

@media (max-width: 767px) and (min-width: 480px) {
  .message { margin-bottom: 12px; }
  .content { max-width: 85%; }
  .avatar { width: 36px; height: 36px; font-size: 18px; margin: 0 8px; }
  .message-bubble { padding: 10px 14px; }
  .time { font-size: 10px; }
}

@media (max-width: 479px) {
  .message { margin-bottom: 10px; }
  .content { max-width: 90%; }
  .avatar { width: 32px; height: 32px; font-size: 16px; margin: 0 6px; }
  .message-bubble { padding: 8px 12px; font-size: 14px; border-radius: 16px; }
  .message.user .message-bubble { border-bottom-right-radius: 4px; }
  .message.assistant .message-bubble { border-bottom-left-radius: 4px; }
  .time { font-size: 9px; }
  .source-tag { font-size: 9px; padding: 1px 6px; }
}
</style>