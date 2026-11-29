# 数值正确性判据（`compilerinfra-bench`）

Bench 通过领域无关骨架包 `compilerinfra_bench`（位于 `compilerinfra/bench/`）统一执行数值正确性核对。所有注册 workload 与自定义 `Workload` 均走同一判据流水线，不按算子名维护随意双阈值，也不把未列出的浮点程序回落到零容差。

## 1. 双参照构造

每个用例的独立数学 oracle 运行两次：

1. **用例 dtype 参照（`reference`）**：在作者声明的工作/输出 dtype 下执行，反映同精度成熟实现的固有舍入与归约误差。若是同语义对比行（显式指定同设备成熟库 `--baseline`，如 ATen SDPA、`torch_mlu` fused AdamW），在 baseline 自身通过核对后，以该库 kernel 的输出作为 `reference`。
2. **FP64 参照（`fp64_reference`）**：输入先按存储 dtype 量化，再提升至 `float64` 执行工作算术；作者在程序中显式写出的中间窄化（如 `probs.to(f16)`、Q8_K 激活量化、AWQ FP16 权重反量化）在 FP64 参照中予以保留。

归约误差随规模增长已由参照实现自身的误差同比例体现，不另造按归约长度推导容差的公式。

## 2. 硬检查（任一不过即失败）

在计算浮点容差前先执行硬检查，硬检查失败直接判定为 bug（`hard_check_bug`）：

- **结构与元数据**：输出树结构、shape、dtype 必须与参照一致。
- **不该写的区域（`SentinelGuard`）**：预绑定输出缓冲前后各填充 256 字节 `0xA5` 越界哨兵，缓冲内部预填对应 dtype 的非有限/特征哨兵位型；`InOut` 或分段输出中不应改写的尾部/掩码外区域（如 `moe_alignment` 未激活的 `expert_blocks[active:] == -1`）必须原样保留。
- **整数、索引、布尔输出**：默认核对精确相等（`exact_integer`）。并列顺序未由合同规定的索引输出（如 `topk_rows`）使用 `IndexLookupSpec` / `verify_indexed_values`：核对索引越界、无重复，并回查源张量对应位置的值落在浮点判据内。
- **NaN 与 Inf（`hard_nan_inf`）**：NaN 位置必须一致，Inf 位置与正负号必须一致。比对基准为舍入到输出 dtype 的 `fp64_reference`；若 `reference` 与舍入后的 `fp64_reference` 在溢出边界不一致，匹配任一方均合法。默认不区分 `±0` 与 NaN 载荷，仅对符号敏感运算启用 `Workload(..., check_signed_zero=True)`。

## 3. 浮点容差（两步判定）

通过硬检查的有限浮点元素依次执行两步判定：

### 第一步：RMS 缩放 `assert_close`

按 PyTorch `torch.testing.assert_close` 默认表取 `(rtol, base_atol)`，并将 `atol = base_atol * RMS(fp64_reference)`（单位尺度输入下与 PyTorch 默认值一致，同时防止真值量级低于 `1e-5` 时全零输出蒙混过关）：

| 输出 dtype | `rtol` | `base_atol` |
|---|---:|---:|
| `float64` | `1e-7` | `1e-7` |
| `float32` | `1.3e-6` | `1e-5` |
| `float16` | `1e-3` | `1e-5` |
| `bfloat16` | `1.6e-2` | `1e-5` |
| `float8_e4m3fn` / `float8_e4m3fnuz` | `0.125` | `1e-3` |
| `float8_e5m2` / `float8_e5m2fnuz` | `0.25` | `1e-4` |

逐元素满足 `|compiled - reference| <= atol + rtol * |reference|` 即以 `dtype_assert_close` 通过。

### 第二步：PyTorch Dynamo `same()` k 倍规则 + 离群点守卫

若第一步未通过，分别计算 `compiled` 与 `reference` 相对 `fp64_reference` 的均方根误差（RMSE）与最大绝对误差（`max_abs`），**两项同时满足**方可以 `dynamo_same` 通过：

1. **整体噪声（RMSE）**：`compiled_rmse <= k * reference_rmse + slack`
   - `FP32` / `FP64` 取 `k = 2`，低精度浮点（`FP16` / `BF16` / `FP8`）取 `k = 3`；
   - 按 `torch/_dynamo/utils.py:same()` 对小张量放宽：`numel <= 10` 取 `k = 10`，`numel <= 500` 取 `k = 8`，`numel < 1000` 或末两维 `1x1` 的四维张量取 `max(k, 3)`；
   - `slack = 1e-5 * RMS(fp64_reference)`。
2. **单点离群守卫（`max_abs`）**：`compiled_max_abs <= 10 * reference_max_abs + slack`，防止百万元素中出现个别大幅错值被均方根稀释。

## 4. 带理由覆盖与语义探针

- **用例覆盖（`ToleranceOverride`）**：仅当作者授予了参照实现未使用的近似许可（如 `fexp_u20`、`afn`、`arcp`）或存在明确的量化截断边界，抑或严格单步舍入需要收紧容差时，才在 workload 中声明 `ToleranceOverride(atol=..., rtol=..., reason=..., citation=...)`。无非空 `reason` 的覆盖在构造期直接拒绝；更严的覆盖（如 `atol=0, rtol=0`）不会回落到 `dynamo_same`。
- **语义探针（`ProbeSpec`）**：针对专门构造反例输入以检测某项禁用变换是否发生的测试（如严格档禁用 FMA、`I.ordered` 溢出顺序、FTZ 边界），使用 `ProbeSpec(forbidden_transform=...)` 逐位核对，并在失败时直接指明违规变换名称。禁止用探针的逐位标准验收常规算子结果。
- **确定性与多尺寸诊断**：默认不要求跨运行逐位确定性（原子归约合法），仅在作者声明确定性时复跑比对。同一 workload 含多个既有尺寸时，`engine` 自动汇总各尺寸的 `compiled_rmse / reference_rmse` 写入 `metadata.size_scaling`，比值随规模显著抬升时给出排查提示，不自动判失败。

## 5. 报告字段与排障指向

每次运行在 `results.json` 的 `metadata.numerical_verdict` 中完整记录：

- `criterion` 与各输出叶节点的 `tolerance_source`、`rtol`、`atol`、`k_multiplier`；
- `permissions`：从编译产物包头或已解析 IR 读取的生效数值许可（`fastmath`、`denormal_mode`、`ir_permissions` 及相对下游默认的 `deviations` 与 `citation`）；
- `compiled_rmse`、`reference_rmse`、`rmse_ratio` 与 `compiled_max_abs`、`reference_max_abs`、`max_abs_ratio`；
- 失败时的 `first_failure`（元素坐标，以及该点上的 `compiled`、`reference`、`fp64` 三个值）与 `next_action`：
  - `hard_check_bug`：NaN/Inf 错位、越界/掩码外写入或整数不等，直接按编译器或绑定 bug 定位；
  - `forbidden_transform`：语义探针命中被禁用的变换；
  - `outlier_element`：RMSE 通过但单点超 `10x`，优先查边界掩码、分支阈值或局部近似指令；
  - `numerical_permission`：存在生效近似许可，核对 `inspect` 许可合同并在确认合法后按 ULP 误差界补齐带出处覆盖；
  - `reduction_order_or_precision`：无近似许可且误差处于参照噪声数倍内，优先查累加精度、求值顺序（`I.fold` vs `I.ordered`）或缺失的宽化转换；
  - `bug_candidate`：无近似许可而误差远超参照噪声，使用 `compilerinfra-dev compare` 逐层比对 IR。
