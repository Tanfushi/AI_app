# Causal UI MVP · 双线因果分析系统

把你流程图里的 **左线(UI特征→因果建模)** 和 **右线(用户行为→验证解释)**
从 0 实现成一个可运行的 MVP。开箱即跑,内置带 ground-truth 的合成数据。

## 快速开始

```bash
cd causal-ui-mvp
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python src/main.py
```

无需任何 key 即可运行(AI 步骤走确定性 mock)。
想让 AI 步骤走**真实 Claude**:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
./venv/bin/python src/main.py
```

## 交互式前端仪表盘

跑完 CLI 会存 `output/report.json`。要看**可交互的可视化**(流程图、因果系数带置信区间对照真值、分人群、UI→行为热力图、两道验证看板):

**方式一 · 双击即看(静态)**
直接用浏览器打开 `index.html`。内置了一份默认数据,零依赖零后端,适合分享。
(此模式下"重跑管线"按钮不可用,因为没有 Python 后端。)

**方式二 · 完整交互(可调参重跑 / 接真实 Claude)**

```bash
./venv/bin/pip install flask
./venv/bin/python server.py
# 浏览器打开 http://127.0.0.1:5000
```

页面上可调**样本数 / 随机种子 / 留出比例**,点「▶ 重跑管线」即时跑完整条 Python 管线看新结果。
设了 `ANTHROPIC_API_KEY` 再启动,AI 步骤就走真实 Claude,徽章会变绿。

前后端映射:`server.py` 是极薄的 Flask 包装,真正的计算在 `src/pipeline.py` 的
`run_pipeline()`(由 CLI 和 API 共用,保证两边结果一致)。


## 流程图 → 代码映射

| 流程图节点 | 文件 | 说明 |
|---|---|---|
| 第1步·原始数据(左右两线) | `data_gen.py` | 页面JSON、背景X、坐标流、转化标签,**埋入已知因果真值** |
| 左线2·AI算出特征 | `features.py` | 从页面JSON读T候选池 + 筛入模集(去低方差/高共线) |
| 左线3·DML建模 | `dml.py` | 自实现Double ML:整体效应+分人群+3项检查 |
| 左线4·翻译成规则 | `rules.py` | 系数→硬规则 / 假设池 |
| 左线5·方案与页面 | `rules.py` | 约束下批量出改进方案 |
| 右线2·坐标→行为指标 | `behavior.py` | 分区、犹豫/注意力/顺滑三类指标 |
| 右线3·AI生成假设 | `behavior.py` | 从行为聚合归纳卡点 |
| 右线4·复用DML | `behavior.py` | UI→行为效应地图 |
| 汇合点·两道验证 | `converge.py` | 行为验证(两地图对照)+实验验证(留出命中) |
| 主编排 | `main.py` | 串起全流程,输出 `output/report.json` |

## 为什么内置 ground truth

合成数据里每个 UI 特征对转化的**真实因果系数是已知的**(见 `data_gen.py`
的 `TRUE_EFFECTS`),且故意制造了混杂(高价值用户既更易转化、又更常见到精简页)。
跑完 DML 后,估计系数的**方向**能否还原真值 + 能否去掉混杂,就是整条管线
是否搭对的检验。运行结果里每个特征都会打印 `(真值=...)` 对照。

> 注:mock 模式下系数量级会被压缩(logit→线性残差回归),但**方向与显著性
> 稳定正确**,这正是因果管线要保证的东西。接真实概率模型可换 logistic 版残差化。

## 落地到真实业务时替换三处

1. `data_gen.generate()` → 接真实订单页 JSON、埋点坐标流、转化标签。
2. `features.extract_features()` 的 mock → 已经会自动调 Claude 读 JSON 语义;
   要读**截图**时,在 `ai.py` 里加 VLM 图片输入即可(改 prompt 不改架构)。
3. `converge.experiment_validation()` → 接真实 A/B 平台的实验结果回填假设池。
