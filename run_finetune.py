"""
LoRA 微调训练及效果评估对比脚本

功能:
  1. 加载 ChatGLM2 基础模型并评估基线性能
  2. 使用校园 QA 数据进行 LoRA 微调
  3. 评估微调后模型性能
  4. 生成微调前后对比报告（控制台 + JSON）

用法:
  python run_finetune.py

输出:
  - 控制台打印对比表格
  - finetuned_model/eval_report.json  详细评估数据
"""

import json
import math
import os
import sys
import time
from collections import Counter

# 将项目根目录加入 sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from model_service.config.settings import settings

# ============================================================
#  评估指标（无第三方依赖，纯 Python 实现）
# ============================================================

def _char_ngrams(text, n):
    """提取字符级 n-gram 及其频次"""
    chars = list(text)
    counter = Counter()
    for i in range(len(chars) - n + 1):
        counter[tuple(chars[i:i + n])] += 1
    return counter


def compute_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """计算字符级 BLEU 分数（适用于中文）"""
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)

    if len(hyp_chars) == 0:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        ref_ng = _char_ngrams(reference, n)
        hyp_ng = _char_ngrams(hypothesis, n)

        clipped = sum(min(hyp_ng[ng], ref_ng.get(ng, 0)) for ng in hyp_ng)
        total = max(sum(hyp_ng.values()), 1)
        precisions.append(clipped / total)

    # 任一 n-gram 精度为 0 时 BLEU = 0
    if any(p == 0 for p in precisions):
        return 0.0

    # 简短惩罚
    bp = min(1.0, math.exp(1 - len(ref_chars) / max(len(hyp_chars), 1)))
    log_avg = sum(math.log(p) for p in precisions) / max_n
    return bp * math.exp(log_avg)


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    """计算 ROUGE-L F1 分数（基于最长公共子序列）"""
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)

    if not ref_chars or not hyp_chars:
        return 0.0

    m, n = len(ref_chars), len(hyp_chars)
    # 空间优化的 LCS
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if ref_chars[i - 1] == hyp_chars[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs_len = prev[n]
    precision = lcs_len / n
    recall = lcs_len / m

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_keyword_accuracy(answer: str, keywords: list) -> float:
    """计算关键词命中率"""
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw in answer)
    return hits / len(keywords)


# ============================================================
#  模型评估
# ============================================================

def load_eval_data():
    """加载评估数据集"""
    eval_path = os.path.join(BASE_DIR, "data", "eval_questions.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_model(llm_manager, eval_data: list, label: str) -> list:
    """
    在评估数据集上运行模型并计算指标。

    返回:
        list[dict]: 每道题的详细评估结果
    """
    results = []
    total = len(eval_data)

    for idx, item in enumerate(eval_data, 1):
        question = item["question"]
        reference = item["reference_answer"]
        keywords = item["keywords"]

        print(f"  [{label}] 第 {idx}/{total} 题: {question[:30]}...")

        start = time.time()
        try:
            answer = llm_manager.generate_text(question)
        except Exception as e:
            answer = f"[生成失败: {e}]"
        elapsed = time.time() - start

        bleu = compute_bleu(reference, answer)
        rouge = compute_rouge_l(reference, answer)
        kw_acc = compute_keyword_accuracy(answer, keywords)

        results.append({
            "question": question,
            "reference": reference,
            "answer": answer,
            "keywords": keywords,
            "bleu": round(bleu, 4),
            "rouge_l": round(rouge, 4),
            "keyword_accuracy": round(kw_acc, 4),
            "response_time": round(elapsed, 2),
        })

    return results


def compute_averages(results: list) -> dict:
    """计算各项指标的平均值"""
    n = len(results)
    if n == 0:
        return {"bleu": 0, "rouge_l": 0, "keyword_accuracy": 0, "response_time": 0}
    return {
        "bleu": round(sum(r["bleu"] for r in results) / n, 4),
        "rouge_l": round(sum(r["rouge_l"] for r in results) / n, 4),
        "keyword_accuracy": round(sum(r["keyword_accuracy"] for r in results) / n, 4),
        "response_time": round(sum(r["response_time"] for r in results) / n, 2),
    }


# ============================================================
#  对比报告
# ============================================================

def generate_report(baseline_results, finetuned_results, training_logs, output_dir):
    """生成微调前后的对比报告"""

    baseline_avg = compute_averages(baseline_results)
    finetuned_avg = compute_averages(finetuned_results)

    # ---------- 控制台输出 ----------
    sep = "=" * 70
    print(f"\n{sep}")
    print("              LoRA 微调效果对比报告")
    print(sep)

    # 训练信息
    print("\n【训练信息】")
    print(f"  训练数据量: 50 条")
    print(f"  LoRA rank (r): 8,  alpha: 32,  dropout: 0.1")
    print(f"  训练轮数: {len(training_logs)}")
    for log in training_logs:
        print(f"    Epoch {log['epoch']}: 平均 Loss = {log['avg_loss']}")

    # 整体指标对比
    print(f"\n{'─' * 70}")
    print(f"{'指标':<20} {'微调前':>12} {'微调后':>12} {'提升':>12}")
    print(f"{'─' * 70}")

    for metric, label in [
        ("bleu", "BLEU-4"),
        ("rouge_l", "ROUGE-L"),
        ("keyword_accuracy", "关键词命中率"),
        ("response_time", "平均响应时间(s)"),
    ]:
        before = baseline_avg[metric]
        after = finetuned_avg[metric]
        if metric == "response_time":
            diff_str = f"{after - before:+.2f}"
        else:
            diff = after - before
            diff_str = f"{diff:+.4f}"
        print(f"  {label:<18} {before:>12.4f} {after:>12.4f} {diff_str:>12}")

    print(f"{'─' * 70}")

    # 逐题对比（展示部分）
    print(f"\n{'─' * 70}")
    print("【逐题回答对比（前 5 题）】")
    print(f"{'─' * 70}")

    show_count = min(5, len(baseline_results))
    for i in range(show_count):
        br = baseline_results[i]
        fr = finetuned_results[i]
        print(f"\n  问题 {i+1}: {br['question']}")
        print(f"  参考答案: {br['reference']}")
        print(f"  微调前:   {br['answer'][:120]}{'...' if len(br['answer']) > 120 else ''}")
        print(f"  微调后:   {fr['answer'][:120]}{'...' if len(fr['answer']) > 120 else ''}")
        print(f"  BLEU:  {br['bleu']:.4f} → {fr['bleu']:.4f}  |  "
              f"关键词: {br['keyword_accuracy']:.2%} → {fr['keyword_accuracy']:.2%}")

    print(f"\n{sep}")

    # ---------- 保存 JSON 报告 ----------
    report = {
        "summary": {
            "baseline": baseline_avg,
            "finetuned": finetuned_avg,
            "improvement": {
                k: round(finetuned_avg[k] - baseline_avg[k], 4)
                for k in baseline_avg
            },
        },
        "training_logs": training_logs,
        "lora_config": {
            "r": 8, "lora_alpha": 32, "lora_dropout": 0.1,
            "target_modules": ["query_key_value"],
        },
        "per_question": [],
    }

    for br, fr in zip(baseline_results, finetuned_results):
        report["per_question"].append({
            "question": br["question"],
            "reference": br["reference"],
            "baseline_answer": br["answer"],
            "finetuned_answer": fr["answer"],
            "baseline_bleu": br["bleu"],
            "finetuned_bleu": fr["bleu"],
            "baseline_rouge_l": br["rouge_l"],
            "finetuned_rouge_l": fr["rouge_l"],
            "baseline_keyword_acc": br["keyword_accuracy"],
            "finetuned_keyword_acc": fr["keyword_accuracy"],
        })

    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n详细报告已保存到: {report_path}")
    return report


# ============================================================
#  主流程
# ============================================================

def main():
    print("=" * 70)
    print("     ChatGLM2 + LoRA 微调训练及效果评估")
    print("=" * 70)

    # ------ Step 1: 加载模型 ------
    print("\n[Step 1/5] 加载基础模型...")
    from model_service.app.core.llm_manager import LLMManager
    manager = LLMManager()
    print(f"模型信息: {manager.get_model_info()}")

    # ------ Step 2: 基线评估 ------
    print("\n[Step 2/5] 评估基线模型（微调前）...")
    eval_data = load_eval_data()
    baseline_results = evaluate_model(manager, eval_data, "基线")
    baseline_avg = compute_averages(baseline_results)
    print(f"  基线平均 BLEU-4:       {baseline_avg['bleu']:.4f}")
    print(f"  基线平均 ROUGE-L:      {baseline_avg['rouge_l']:.4f}")
    print(f"  基线平均关键词命中率:  {baseline_avg['keyword_accuracy']:.4f}")

    # ------ Step 3: LoRA 微调 ------
    print("\n[Step 3/5] 开始 LoRA 微调训练...")
    dataset_path = os.path.join(BASE_DIR, "data", "finetune_dataset.json")
    output_dir = settings.FINETUNE_OUTPUT_DIR
    output_dir, training_logs = manager.finetune_model(dataset_path, output_dir)

    # ------ Step 4: 微调后评估 ------
    print("\n[Step 4/5] 评估微调后模型...")
    finetuned_results = evaluate_model(manager, eval_data, "微调后")
    finetuned_avg = compute_averages(finetuned_results)
    print(f"  微调后平均 BLEU-4:       {finetuned_avg['bleu']:.4f}")
    print(f"  微调后平均 ROUGE-L:      {finetuned_avg['rouge_l']:.4f}")
    print(f"  微调后平均关键词命中率:  {finetuned_avg['keyword_accuracy']:.4f}")

    # ------ Step 5: 对比报告 ------
    print("\n[Step 5/5] 生成对比报告...")
    generate_report(baseline_results, finetuned_results, training_logs, output_dir)

    print("\n全部流程完成！")


if __name__ == "__main__":
    main()
