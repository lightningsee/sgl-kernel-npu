# FusedDeepMoe 回归记录

记录日期为 2026-12-08。A3 已通过用户上板验证，jitter 的单项结果待确认。A5 固定列 drop 是本轮新增用例，设备结果待确认。

| 平台 | 场景 | 状态 | 验收项 |
|---|---|---|---|
| A3 | 四卡回归 | 用户报告跑通 | 已验证的逐项日志可在后续补录 |
| A3 | 四卡 token jitter | 待单独确认 | 本地 token 数 `[28, 28, 32, 34]`，共同通信容量 `34`，精度和接收计数通过 |
| A5 | E4M3 固定丢第 0 列 | 待上板 | 4 卡、每卡 32 个 token、`top-k=2`，共 128 条有效路由，baseline 和 fused 计数都与独立期望一致 |

## 补跑命令

```bash
# A3 单独补测 jitter
bash run_fused_deep_moe_jitter_test.sh a3

# A5 单独补测固定列 drop
HCCL_BUFFSIZE=1024 python3 -u tests/python/deepep/test_fused_deep_moe.py \
  --quant fp8_e4m3 --num-processes 4 --num-tokens 32 --num-experts 32 \
  --num-topk 2 --topk-drop-col 0 --num-warmups 3 --num-tests 10
```

A5 的 fused 输入保留 `top-k=2` 的形状并用 `-1` 标记丢弃列。MC2 baseline 只保留有效列，两边的有效 expert 工作量相同，路由张量形状分别是两列和一列。这个用例以精度和接收计数为验收项。
