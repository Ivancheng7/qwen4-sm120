# verify/

本目录用于存放基于 PyTorch / 真实 `Qwen4-35B-A3B` 权重（通过 `$QWEN4_MODEL_DIR` / `--gguf` 只读引用）的端到端数值校验与层间对齐脚本。

> 红线：`PyTorch`、`cuBLASLt` 与参考推理框架只允许出现在 `verify/` 与 `bench/` 中作为铁面裁判，绝不进入核心库 `libqwen4_sm120`。
