import re
from typing import Any, Dict, List
from collections import Counter

REWARD_NAME = "ocr_wer_f1"
REWARD_TYPE = "sequential"


def _normalize(text: str) -> str:
    """简单归一化：去掉首尾空白、合并多余空格。"""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _tokenize(text: str) -> List[str]:
    """
    词级分词：
    - 统一转小写
    - 按空格切分
    需要区分大小写或保留更多信息时，可以再改这里。
    """
    text = _normalize(text.lower())
    if not text:
        return []
    return text.split(" ")


def _edit_distance(ref: List[str], hyp: List[str]) -> int:
    """标准 Levenshtein 编辑距离（基于词序列）。"""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # 删除
                dp[i][j - 1] + 1,      # 插入
                dp[i - 1][j - 1] + cost,  # 替换 / 保留
            )
    return dp[n][m]


def _wer_score(ref_tokens: List[str], hyp_tokens: List[str]) -> float:
    """
    WER 原始定义是错误率（越小越好），这里转成“WER 得分”：
      wer_raw = edit_distance / max(len(ref), 1)
      wer_score = 1 - wer_raw
    范围约在 [0, 1] 之间，越大越好。
    """
    if not ref_tokens and not hyp_tokens:
        return 1.0  # 都为空视为完美
    if not ref_tokens:
        # 参考为空但有输出，一般直接视作 0 分
        return 0.0

    dist = _edit_distance(ref_tokens, hyp_tokens)
    wer_raw = dist / len(ref_tokens)
    wer_score = 1.0 - wer_raw
    # 数值上做个简单截断，避免极端情况超界
    return max(0.0, min(1.0, wer_score))


def _f1_score(ref_tokens: List[str], hyp_tokens: List[str]) -> float:
    """
    词级 F1，基于 bag-of-words（多重集）：
      - 交集大小 = min(词频)
      - P = 交集 / 预测词数
      - R = 交集 / 参考词数
      - F1 = 2 * P * R / (P + R)
    """
    if not ref_tokens and not hyp_tokens:
        return 1.0  # 都为空视为完全匹配
    if not hyp_tokens:
        return 0.0

    ref_c = Counter(ref_tokens)
    hyp_c = Counter(hyp_tokens)
    common = sum((ref_c & hyp_c).values())

    if common == 0:
        return 0.0

    precision = common / len(hyp_tokens)
    recall = common / len(ref_tokens) if ref_tokens else 0.0

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def compute_score(reward_input: Dict[str, Any]) -> Dict[str, float]:
    """
    reward_input["response"]: 模型输出的完整识别文本（你希望模型只输出这个）
    reward_input["ground_truth"]: 标注的正确文本
    """
    pred_raw = reward_input.get("response", "") or ""
    gt_raw = reward_input.get("ground_truth", "") or ""

    pred_tokens = _tokenize(pred_raw)
    gt_tokens = _tokenize(gt_raw)

    wer = _wer_score(gt_tokens, pred_tokens)   # 已经是“得分”，越大越好
    f1 = _f1_score(gt_tokens, pred_tokens)     # [0,1]，越大越好

    overall = wer + f1  # 最终 reward = WER 得分 + F1 得分，范围大约在 [0, 2]

    return {
        "overall": overall,
        "wer_score": wer,
        "f1_score": f1,
    }