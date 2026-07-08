"""
左线【第2步·算出特征】—— AI 从页面 JSON 读出 T 候选特征

流程图原文:
  T 候选池(持续扩充):信息量、金额、选项、优惠呈现、默认引导、行动成本...
  T 入模集:筛掉总一起变的,留下真有变化的少数硬特征
  AI 做什么:LLM 读文案语义、VLM 读截图视觉
  为什么:规则只会数数,AI 读得懂内容;加新特征改 prompt 就行,不用重新开发

这里的 mock 用规则从 JSON 精确读回特征(等价于"完美的 AI");
接真 Claude 时,同样的 JSON 喂给 LLM 让它读语义。
"""
import numpy as np
from ai import ai_json


# T 候选池:名称 + 从页面 JSON 读取的语义说明(改 prompt 就能扩充)
CANDIDATE_POOL = {
    "n_options":        "options 区可选套餐的数量",
    "info_density":     "info 区信息行数归一化后的信息量",
    "promo_prominence": "promo 优惠横幅的醒目程度(是否可见+尺寸)",
    "default_guided":   "是否存在被标记为 recommended 的默认引导项",
    "action_cost":      "cta 区需要用户填写的表单项数量(行动成本)",
}


def _read_features_from_json(page_json):
    """规则读取(mock=完美AI)。真 AI 时这段逻辑由 LLM 完成。"""
    sec = {s["zone"]: s for s in page_json["sections"]}
    n_opt = len(sec["options"]["options"])
    info_lines = sec["info"]["lines"]
    promo = sec["promo"]
    promo_score = (0.0 if not promo["visible"]
                   else 0.8 if promo["size"] == "large" else 0.45)
    default_guided = int(any(o.get("recommended") for o in sec["options"]["options"]))
    form_fields = sec["cta"]["form_fields"]
    return {
        "n_options": (n_opt - 4) / 2.0,               # 与 data_gen 一致的中心化
        "info_density": (info_lines - 3) / 7.0,
        "promo_prominence": promo_score,
        "default_guided": default_guided,
        "action_cost": form_fields / 4.0,
    }


def extract_features(data):
    """对每笔订单抽取 T 候选特征。返回 (T_matrix, feature_names)。"""
    def mock_fn(pj=None):
        return {"features": _read_features_from_json(pj)}

    names = list(CANDIDATE_POOL.keys())
    rows = []
    for d in data:
        pj = d["page_json"]
        system = ("你是 UI 分析专家。给你一份电商确认订单页的结构化 JSON,"
                  "请读出以下 UI 特征并归一化:\n" +
                  "\n".join(f"- {k}: {v}" for k, v in CANDIDATE_POOL.items()))
        user = ("页面 JSON:\n" + str(pj) +
                '\n\n返回格式: {"features": {特征名: 数值, ...}},数值范围参考:'
                "n_options 用 (个数-4)/2, info_density/action_cost 用 0~1, "
                "promo_prominence 用 0~1, default_guided 用 0 或 1。")
        out = ai_json(system, user, mock_fn=lambda pj=pj: mock_fn(pj))
        f = out["features"]
        rows.append([float(f.get(n, 0.0)) for n in names])
    return np.array(rows), names


def select_modeling_set(T, names, var_threshold=1e-4, corr_threshold=0.95):
    """
    T 入模集:筛掉几乎不变的、以及和别人总一起变的(高共线),
    留下真有独立变化的硬特征。对应"筛掉总一起变的"。
    """
    keep = list(range(len(names)))
    # 1) 去掉方差过低(基本不变)
    variances = T.var(axis=0)
    keep = [i for i in keep if variances[i] > var_threshold]
    # 2) 去掉高相关中的冗余项
    if len(keep) > 1:
        sub = T[:, keep]
        corr = np.corrcoef(sub, rowvar=False)
        drop = set()
        for a in range(len(keep)):
            for b in range(a + 1, len(keep)):
                if abs(corr[a, b]) > corr_threshold and keep[b] not in drop:
                    drop.add(keep[b])
        keep = [i for i in keep if i not in drop]
    kept_names = [names[i] for i in keep]
    return T[:, keep], kept_names
