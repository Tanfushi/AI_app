"""
AI 抽象层 —— 统一封装"调 Claude / 用 mock"。

设计原则:所有 AI 步骤(左线特征抽取、规则翻译、方案生成;右线路径归纳)
都通过 ai_json() 这一个入口。有 ANTHROPIC_API_KEY 就真调 Claude,
没有就走确定性 mock。上层代码完全不用关心走了哪条路。

对应流程图里反复出现的紫色 [AI] 标记 + "为什么用 AI"。
"""
import json
from config import USE_REAL_AI, AI_MODEL


def ai_json(system, user, mock_fn):
    """
    让 AI 返回结构化 JSON。
      system/user : 提示词
      mock_fn     : 无 key 时调用的确定性替身,签名 mock_fn()->dict
    返回 dict。
    """
    if not USE_REAL_AI:
        return mock_fn()

    import anthropic
    client = anthropic.Anthropic()
    # 强约束只输出 JSON
    sys = system + "\n\n只输出一个合法 JSON 对象,不要任何解释文字或 markdown 代码块。"
    resp = client.messages.create(
        model=AI_MODEL,
        max_tokens=2000,
        system=sys,
        messages=[{"role": "user", "content": user}],
    )
    text = resp.content[0].text.strip()
    # 容错:剥掉可能的 ```json 包裹
    if text.startswith("```"):
        text = text.split("```")[1].lstrip("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 真 AI 偶尔跑偏时,退回 mock 保证管线不断
        return mock_fn()


def ai_mode_banner():
    return f"[AI] 真实 Claude ({AI_MODEL})" if USE_REAL_AI else "[AI] 确定性 mock(未设 ANTHROPIC_API_KEY)"
