<script setup>
import { ref, watch } from 'vue'

const props = defineProps({
  settings: {
    type: Object,
    default: () => ({
      useKnowledgeBase: true,
      enableVoiceRecognition: false,
      enableVoiceSynthesis: false,
      voiceSpeed: 1.0
    })
  }
})

const emit = defineEmits(['update:settings'])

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
</script>

<template>
  <div class="settings-panel">
    <h3 class="settings-title">设置</h3>
    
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
    </div>
    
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
  </div>
</template>

<style scoped>
.settings-panel {
  background-color: #fff;
  border-radius: 8px;
  padding: 20px;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
  max-width: 400px;
  width: 100%;
}

.settings-title {
  margin: 0 0 20px 0;
  font-size: 20px;
  color: #333;
  border-bottom: 1px solid #e0e0e0;
  padding-bottom: 12px;
}

.settings-section {
  margin-bottom: 24px;
}

.section-title {
  margin: 0 0 16px 0;
  font-size: 16px;
  color: #555;
  font-weight: 600;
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

.setting-label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}

.setting-label span:first-child {
  font-size: 14px;
  color: #333;
  font-weight: 500;
}

.setting-description {
  font-size: 12px;
  color: #666;
}

.setting-value {
  font-size: 12px;
  color: #007bff;
  font-weight: 600;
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
}

.speed-slider::-moz-range-thumb {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #007bff;
  cursor: pointer;
  border: none;
}
</style>