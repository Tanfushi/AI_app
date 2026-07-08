"""
数据生成器 —— 对应流程图【第1步·原始数据】(左右两线)

产出三样东西,并埋入已知的因果真值(ground truth):
  1) 页面 JSON:每笔订单一份,记录当时页面长什么样(左线原料)
  2) 用户/订单背景 X:只用下单前的信息(混杂变量,DML 要控制它)
  3) 坐标流:点击+滑动,覆盖页面所有位置(右线原料)
以及转化标签 y。

为什么要埋真值:合成数据里我们"知道"每个 UI 特征对转化的真实效应,
跑完 DML 后拿估计值和真值对比,就能证明整条因果管线没搭错。
"""
import numpy as np
from config import SEED, N_ORDERS, PAGE_ZONES, PAGE_W, PAGE_H

# ============ 已知因果真值(ground truth)============
# 每个 UI 特征对"转化 logit"的真实因果系数。DML 的任务就是把它们估出来。
TRUE_EFFECTS = {
    "n_options":        -0.45,   # 选项越多 → 越犹豫 → 转化下降(核心待验证假设)
    "info_density":     -0.20,   # 信息量过载 → 轻微下降
    "promo_prominence":  0.55,   # 优惠越突出 → 转化上升
    "default_guided":    0.35,   # 有默认引导 → 上升
    "action_cost":      -0.30,   # 行动成本(填写项/步骤)→ 下降
}

# 混杂变量对转化的真实影响 + 对 UI 的影响(制造"总一起变"的假象,考验 DML 去混杂能力)
def _true_conversion_logit(feat, x):
    base = -0.3
    eff = sum(TRUE_EFFECTS[k] * feat[k] for k in TRUE_EFFECTS)
    # 混杂:高价值用户既更容易转化,又更常看到"精简页面"(运营偏好)
    conf = 0.8 * x["user_value"] + 0.4 * x["is_returning"] - 0.3 * x["order_amount_z"]
    return base + eff + conf


def generate(n=N_ORDERS, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        # ---- 用户/订单背景 X(只用下单前信息)----
        user_value = rng.normal(0, 1)                    # 用户价值分(标准化)
        is_returning = int(rng.random() < 0.4)           # 是否老客
        order_amount_z = rng.normal(0, 1)                # 订单金额(标准化)
        device_ios = int(rng.random() < 0.5)
        x = {
            "user_value": user_value,
            "is_returning": is_returning,
            "order_amount_z": order_amount_z,
            "device_ios": device_ios,
        }

        # ---- UI 特征(受混杂影响:高价值用户更常见到精简页)----
        # n_options 受 user_value 负向牵引 → 制造混杂
        n_options = int(np.clip(round(rng.normal(4 - 0.8 * user_value, 1.2)), 1, 8))
        info_density = float(np.clip(rng.normal(0.5 - 0.15 * user_value, 0.2), 0, 1))
        promo_prominence = float(np.clip(rng.normal(0.5, 0.25), 0, 1))
        default_guided = int(rng.random() < 0.5 + 0.1 * is_returning)
        action_cost = float(np.clip(rng.normal(0.5, 0.2), 0, 1))
        feat = {
            "n_options": (n_options - 4) / 2.0,   # 中心化,便于系数解释
            "info_density": info_density,
            "promo_prominence": promo_prominence,
            "default_guided": default_guided,
            "action_cost": action_cost,
        }

        # ---- 转化标签 y ----
        logit = _true_conversion_logit(feat, x)
        p = 1 / (1 + np.exp(-logit))
        converted = int(rng.random() < p)

        # ---- 页面 JSON(左线原料:AI 之后从这里"读"出特征)----
        page_json = _build_page_json(rng, n_options, info_density,
                                     promo_prominence, default_guided, action_cost)

        # ---- 坐标流(右线原料)----
        # 犹豫的人(n_options 大 & 未转化)在 options 区来回点更多
        coord_stream = _build_coord_stream(rng, n_options, converted, action_cost)

        rows.append({
            "order_id": i,
            "x": x,
            "ui_feat_true": feat,          # 供校验用(现实中不存在,靠 AI 从 JSON 读)
            "page_json": page_json,
            "coord_stream": coord_stream,
            "converted": converted,
        })
    return rows


def _build_page_json(rng, n_options, info_density, promo, default_guided, action_cost):
    """构造一份贴近真实的页面结构 JSON,AI 之后要从这里读回特征。"""
    options = [{"id": f"opt_{k}", "label": f"套餐{k+1}",
                "recommended": bool(default_guided and k == 0)}
               for k in range(n_options)]
    return {
        "sections": [
            {"zone": "header", "type": "title", "text": "确认订单"},
            {"zone": "info", "type": "detail",
             "lines": int(round(3 + info_density * 7))},   # 信息量 → 行数
            {"zone": "options", "type": "selector", "options": options},
            {"zone": "promo", "type": "banner",
             "visible": promo > 0.4, "size": "large" if promo > 0.7 else "small",
             "text": "限时立减 ¥20"},
            {"zone": "cta", "type": "button", "text": "立即支付",
             "form_fields": int(round(action_cost * 4))},  # 行动成本 → 填写项数
        ]
    }


def _build_coord_stream(rng, n_options, converted, action_cost):
    """
    生成点击+滑动坐标流。埋入行为真值:
      犹豫人群(选项多且没转化)→ options 区反复点击、来回切换更多。
    """
    zone_y = {"header": 60, "info": 300, "options": 620, "promo": 850, "cta": 1080}
    events = []
    # 基础浏览:自上而下滑动
    for y in range(0, PAGE_H, 120):
        events.append({"type": "scroll", "x": PAGE_W // 2,
                       "y": int(y + rng.normal(0, 15))})
    # options 区点击:犹豫度决定点击次数
    hesitation = (n_options >= 5) and (converted == 0)
    n_clicks = rng.integers(4, 9) if hesitation else rng.integers(1, 3)
    for _ in range(int(n_clicks)):
        events.append({"type": "click",
                       "x": int(rng.uniform(40, PAGE_W - 40)),
                       "y": int(zone_y["options"] + rng.normal(0, 40))})
    # 行动成本高 → 在 cta/表单区停留更久(多几次点击)
    for _ in range(int(round(action_cost * 3))):
        events.append({"type": "click",
                       "x": int(rng.uniform(40, PAGE_W - 40)),
                       "y": int(zone_y["cta"] + rng.normal(0, 30))})
    # 转化的人最后点 cta
    if converted:
        events.append({"type": "click", "x": PAGE_W // 2, "y": zone_y["cta"]})
    return events


def zone_of(y):
    """把 y 坐标翻译成页面分区(右线第2步基础)。"""
    bounds = [(0, 150, "header"), (150, 480, "info"), (480, 760, "options"),
              (760, 980, "promo"), (980, PAGE_H, "cta")]
    for lo, hi, name in bounds:
        if lo <= y < hi:
            return name
    return "cta"


if __name__ == "__main__":
    data = generate(50)
    print(f"生成 {len(data)} 条样本")
    print("转化率:", np.mean([d["converted"] for d in data]))
    print("样例页面 JSON:", data[0]["page_json"]["sections"][2])
    print("样例坐标流长度:", len(data[0]["coord_stream"]))
