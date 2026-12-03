"""端到端示例 03：闭环优化 agent（设计 -> 计算/实验 -> 分析 -> 再推荐）。

任务：在一个二维成分-工艺空间里，最大化"硬度"类目标属性。

循环结构（就是材料闭环发现的最小骨架）:

    loop:
        1. propose_composition  用已有历史 + 候选空间做 EI 推荐（Tier V：代理模型）
        2. "实验/计算"           这里用确定性 oracle 模拟真实验证（Tier III）
        3. log_experiment       入库（provenance）
        4. 更新历史，进入下一轮
    停止：达到迭代轮数或目标阈值

**关键教学点**：闭环里的"真值"必须是外部 oracle（实验或高保真计算），
不能是 agent 自己说"这个预测很好"。本例子里的 oracle 是确定性函数；真实项目
里请换成你的实验测量或 DFT/MD 结果。

运行::

    python examples/03_closed_loop_optimization.py
"""

from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from matagentbook.tools import ledger, log_experiment, propose_composition  # noqa: E402

# --------------------------------------------------------------------------------------
# 真实世界的"oracle"：本示例用一个光滑的地形函数代替实验/DFT。
# 真实项目里应替换为：调用你的实验平台 API / 提交 DFT 任务 / 读取仪器数据。
# --------------------------------------------------------------------------------------
def ground_truth(x: float, y: float) -> float:
    """要最大化的目标（例如硬度）。带一点"真实世界噪声"。"""
    base = 120 - 6 * (x - 4.0) ** 2 - 4 * (y - 3.0) ** 2 + 3 * x * y
    noise = np.random.default_rng(int(1e6 * x + y)).normal(0, 1.0)
    return float(base + noise)


def main(seed_batch: int = 8, rounds: int = 6, batch: int = 2, target_value: float = 135.0) -> int:
    rng = np.random.default_rng(0)

    # --- 候选空间：成分(4 个等级) x 工艺温度(5 个等级) 的网格，共 20 个可试点
    candidates = pd.DataFrame(
        [(x, y) for x in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] for y in [1.0, 2.0, 3.0, 4.0, 5.0]],
        columns=["x", "y"],
    )

    # --- 初始实验：随机做 seed_batch 个
    idx0 = rng.choice(len(candidates), size=seed_batch, replace=False)
    history = candidates.iloc[idx0].copy()
    history["hardness"] = [ground_truth(r.x, r.y) for r in history.itertuples()]

    def record(df: pd.DataFrame, note: str) -> None:
        """把一批实验结果登记进台账。

        这里直接调用 ``log_experiment`` 工具底层函数（``.func``），等价于让 agent
        调用该工具——区别只是没有走 LLM 决策。真实项目里这一步通常就是 agent
        调用 ``log_experiment``。
        """
        for _, row in df.iterrows():
            payload = {"x": float(row["x"]), "y": float(row["y"]),
                       "hardness": float(row["hardness"])}
            log_experiment.func("experiment", json.dumps(payload), note)

    record(history, "初始随机设计")

    best = float(history["hardness"].max())
    tested = set(zip(history["x"], history["y"]))

    print(f"初始 {len(history)} 个实验完成，最好值 {best:.2f}")

    for it in range(1, rounds + 1):
        # ---- 1) 代理推荐：注意要把"已测过的点"从候选里剔掉
        remaining = candidates[
            ~candidates.apply(lambda r: (r["x"], r["y"]) in tested, axis=1)
        ].reset_index(drop=True)
        if remaining.empty:
            print("候选空间已穷尽，提前结束。")
            break

        res = propose_composition.func(
            history_csv=history.to_csv(index=False),
            candidates_csv=remaining.to_csv(index=False),
            target="hardness",
            maximize=True,
            batch=batch,
        )
        rec = json.loads(res)
        print(f"\n第 {it} 轮推荐（模型={rec['model']}）：")
        for r in rec["recommended"]:
            print(f"  点 {r['features']}  预测={r['pred']:.2f} ± {r['std']:.2f}  EI={r['ei']:.3f}")

        # ---- 2) 真实 oracle 验证（这一句在真实项目里换成实验/DFT）
        new_rows = []
        for r in rec["recommended"]:
            x, y = r["features"]["x"], r["features"]["y"]
            if (x, y) in tested:
                continue
            tested.add((x, y))
            new_rows.append({"x": x, "y": y, "hardness": ground_truth(x, y)})
        if not new_rows:
            continue
        new_df = pd.DataFrame(new_rows)
        history = pd.concat([history, new_df], ignore_index=True)
        record(new_df, f"第 {it} 轮 BO 推荐")
        best = max(best, float(new_df["hardness"].max()))
        print("  实测：", [f"({r['x']},{r['y']})->{r['hardness']:.2f}" for r in new_rows])
        print(f"  当前最好 {best:.2f}")

        # ---- 3) 停止条件
        if best >= target_value:
            print(f"达到目标阈值 {target_value}，停止。")
            break

    print(f"\n总结：共 {len(history)} 个实验，最好值 {best:.2f}。")
    print("台账条目数：", len(ledger()))
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    history.to_csv(os.path.join(out_dir, "demo_bo_history.csv"), index=False)
    with open(os.path.join(out_dir, "demo_bo_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(ledger(), f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
