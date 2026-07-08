"""全局配置。所有路径、随机种子、AI 开关集中在这里。"""
import os

# ---- 随机种子:保证每次跑出来的合成数据/结果可复现 ----
SEED = 42

# ---- 数据规模 ----
N_ORDERS = 4000          # 订单数(每笔订单 = 一个页面曝光样本)
HOLDOUT_FRAC = 0.25      # 留出验证集比例(不参与 DML 训练)

# ---- 页面分区(右线坐标流按分区翻译成行为) ----
PAGE_ZONES = ["header", "info", "options", "promo", "cta"]
PAGE_W, PAGE_H = 375, 1200   # 模拟手机页高

# ---- AI 开关 ----
# 有 ANTHROPIC_API_KEY 就调 Claude,否则用确定性 mock。二者接口一致。
USE_REAL_AI = bool(os.environ.get("ANTHROPIC_API_KEY"))
AI_MODEL = "claude-opus-4-8"

# ---- 输出目录 ----
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(ROOT), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
