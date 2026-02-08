<script setup>
const props = defineProps({
  message: {
    type: Object,
    required: true
  }
})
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
      <div class="time">
        {{ new Date(message.timestamp).toLocaleTimeString() }}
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
  background-color: #f0f2f5;
  box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
  transition: transform 0.2s;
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
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
  position: relative;
  transition: transform 0.2s, box-shadow 0.2s;
}

.message-bubble:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
}

.message.user .message-bubble {
  background: linear-gradient(135deg, #007bff, #0056b3);
  color: white;
  border-bottom-right-radius: 6px;
}

.message.assistant .message-bubble {
  background: linear-gradient(135deg, #ffffff, #f8f9fa);
  color: #333;
  border-bottom-left-radius: 6px;
  border: 1px solid #e9ecef;
}

.time {
  font-size: 11px;
  color: #888;
  margin-top: 6px;
  align-self: flex-end;
  opacity: 0.8;
  font-weight: 300;
}

.message.user .time {
  align-self: flex-start;
  color: rgba(255, 255, 255, 0.7);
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

/* 响应式设计 */
/* 大屏设备 */
@media (min-width: 1024px) {
  .content {
    max-width: 70%;
  }
  
  .avatar {
    width: 48px;
    height: 48px;
    font-size: 24px;
    margin: 0 16px;
  }
  
  .message-bubble {
    padding: 16px 20px;
    font-size: 16px;
  }
  
  .time {
    font-size: 12px;
    margin-top: 8px;
  }
}

/* 平板设备 */
@media (max-width: 1023px) and (min-width: 768px) {
  .content {
    max-width: 80%;
  }
  
  .avatar {
    width: 40px;
    height: 40px;
    font-size: 20px;
    margin: 0 10px;
  }
  
  .message-bubble {
    padding: 12px 16px;
  }
}

/* 小屏平板和手机 */
@media (max-width: 767px) and (min-width: 480px) {
  .message {
    margin-bottom: 12px;
  }
  
  .content {
    max-width: 85%;
  }
  
  .avatar {
    width: 36px;
    height: 36px;
    font-size: 18px;
    margin: 0 8px;
  }
  
  .message-bubble {
    padding: 10px 14px;
  }
  
  .time {
    font-size: 10px;
  }
}

/* 小屏手机 */
@media (max-width: 479px) {
  .message {
    margin-bottom: 10px;
  }
  
  .content {
    max-width: 90%;
  }
  
  .avatar {
    width: 32px;
    height: 32px;
    font-size: 16px;
    margin: 0 6px;
  }
  
  .message-bubble {
    padding: 8px 12px;
    font-size: 14px;
    border-radius: 16px;
  }
  
  .message.user .message-bubble {
    border-bottom-right-radius: 4px;
  }
  
  .message.assistant .message-bubble {
    border-bottom-left-radius: 4px;
  }
  
  .time {
    font-size: 9px;
    margin-top: 4px;
  }
}
</style>