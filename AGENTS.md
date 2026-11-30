# IntentDSL Bench

- Build usable operator benchmarks; separate workloads, implementations, execution environments and measurement.
- A baseline is a selected implementation, not an oracle or a compiler target. Keep workloads which expose Intent expression, compilation, correctness or performance gaps.
- Do not modify compiler algorithms/lowering to make benchmark outcomes pass. Do not relax tolerances or silently replace implementations/timing methods.
- No hash, SHA or checksum based artifact/source verification. Run outputs default to XDG state (`${XDG_STATE_HOME:-~/.local/state}/intent-bench`), writing each invocation to `runs/<id>/` and atomically updating `latest` without deleting prior runs. Device locks are acquired in-place by the `compilerinfra-bench` device layer at `/tmp/compilerinfra-<device>.lock`. Credentials remain outside source and output.
- Use apply_patch for semantic changes. Preserve unrelated work in sibling repositories. Do not push without explicit authorization.
- Existing upstream code retains its attribution. Historical results are observations, not current validation.
- Deliver reusable interfaces, implementations and plugin capabilities. Do not add test files or expand test runs unless the user requests them; use only necessary direct invocations to confirm the requested tool behavior.
- FlagGems is not an active baseline or oracle.
- Intent owns local target discovery, compilation, ABI binding and native launch. Bench runs in-place on the target machine (no SSH/`scp`/Base64 `WorkerSession`), calling `intentdsl.jit` with an explicit backend and binding native libraries (`cnnl`, `ggml`) in-process via `ctypes`. CLI, API, MCP and suites submit RunRequest through service.run.
- Author kernels and complete programs live in the `Intent` checkout under `examples/<domain>/` (loaded via `INTENT_ROOT` or `environment.intent_root`). Declaration queries do not compile or probe devices. Experiments keep explicit protocols and historical results; daily defaults do not rewrite paper timing or Agent first submissions.
- Default measurements cover prepared operator execution. GPU uses graph replay with device timing events; input reset/cache eviction stay outside the measured graph. Python/framework wrappers are lazy, opt-in through host_call, and are not normal benchmark output. Keep all algorithm-required kernels and state updates inside the operator.

## 登记查询与单点生长

完整架构与边界说明以 `compilerinfra` 的 [doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md)（并列克隆时即 `../compilerinfra/doc/bench.md`）为准，不在此重复维护副本。扩展前先用只读查询定位真实登记位置、可达出口、设备与参照实现（登记期零编译、不导入设备 SDK）：

```sh
compilerinfra-agent --workspace ../compilerinfra/projects/intentdsl bench-list '{"exit": "triton"}'
compilerinfra-agent --workspace ../compilerinfra/projects/intentdsl bench-describe <workload>
```

禁止新增按批次或里程碑命名的文件（如 `group8`），四类扩展各自只改一处：

1. **新增出口**：只改产品仓 `exits/<exit>/`（声明 `device_kind`），Bench 动态枚举出口。
2. **新增设备**：只改骨架 `compilerinfra/bench/compilerinfra_bench/devices/<kind>.py`（`DeviceAdapter` 自动发现）。
3. **新增参照实现**：只改本仓 `src/intent_bench/providers/<lib>.py`（`ReferenceProvider` 自动发现，tag 对骨架不透明）。
4. **新增 workload**：作者程序写在产品仓 `examples/<domain>/`；Bench 侧只改本仓对应领域文件 `src/intent_bench/workloads/<domain>.py`（登记输入、数学 oracle、参测 tag 与必要的带理由覆盖）。

## 数值正确

正确指结果落在作者合同允许的范围内，不要求和某个参照逐位相同。浮点输出以同输入的 FP64 结果为准计误差：先按 dtype 默认容差比较；不通过时，编译结果的误差不超过参照实现自身误差的 k 倍也算正确（PyTorch Dynamo `same()`）。整数、索引、布尔和特殊值核对精确值。只有严格档下正确舍入的单步运算、作者声明的求值顺序和检测禁用变换的语义探针才逐位核对。NaN 或 Inf 位置不同、写了不该写的元素，即使误差在容差内也是错误。判据和用法见 [docs/numerics.md](docs/numerics.md) 与 [doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md)。要求更严或更松，同样要给出处或在此判据下失败的用例。
