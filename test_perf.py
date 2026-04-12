"""精确测量 LLM 各阶段耗时（优化后）- 输出到文件"""
import sys
import time
import traceback
import torch

LOG = "test_perf_result.txt"

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# 清空日志
open(LOG, "w").close()

try:
    t0 = time.time()
    from model_service.app.core.llm_manager import LLMManager
    t1 = time.time()
    log(f"[1] import 耗时: {t1-t0:.1f}s")

    t2 = time.time()
    manager = LLMManager()
    t3 = time.time()
    log(f"[2] 模型加载+预解压耗时: {t3-t2:.1f}s")
    log(f"    模型 dtype: {next(manager.model.parameters()).dtype}")

    prompt = "你好"
    t4 = time.time()
    with torch.no_grad():
        response, _ = manager.model.chat(
            manager.tokenizer, prompt, history=[],
            max_length=256,
            temperature=0.7, top_p=0.95
        )
    t5 = time.time()
    log(f"[3] 推理耗时 (max_length=256): {t5-t4:.1f}s")
    log(f"    回答: {response[:200]}")
    log(f"\n总耗时: {t5-t0:.1f}s")
except Exception as e:
    log(f"ERROR: {e}")
    traceback.print_exc(file=open(LOG, "a"))
    sys.exit(1)
