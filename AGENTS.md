# IntentDSL Bench

- Build usable operator benchmarks; separate workloads, implementations, execution environments and measurement.
- A baseline is a selected implementation, not an oracle or a compiler target. Keep workloads which expose Intent expression, compilation, correctness or performance gaps.
- Do not modify compiler algorithms/lowering to make benchmark outcomes pass. Do not relax tolerances or silently replace implementations/timing methods.
- No hash, SHA or checksum based artifact/source verification. All run products belong to the configured output root: latest, daily, experiments, cache, build and work. Credentials remain outside source and output.
- Use apply_patch for semantic changes. Preserve unrelated work in sibling repositories. Do not push without explicit authorization.
- Existing upstream code retains its attribution. Historical results are observations, not current validation.
- Deliver reusable interfaces, implementations and plugin capabilities. Do not add test files or expand test runs unless the user requests them; use only necessary direct invocations to confirm the requested tool behavior.
- FlagGems is not an active baseline or oracle. Historical source and identifiers may be retained in the archive.
- Intent owns local target discovery, compilation, ABI binding and native launch. Bench adapters call intent.jit with an explicit backend; they never fill hardware facts or export from a controller to impersonate native JIT. Baseline adapters own their independent library bindings. Local/SSH transport belongs to execution.py; machine settings belong to external profiles. CLI, API, MCP and suites submit RunRequest through service.run.
- Author kernels and 30 complete programs are imported from the installed intent.examples package. Declaration queries do not compile or probe devices. Experiments keep explicit protocols and historical results; daily defaults do not rewrite paper timing or Agent first submissions.
- Default measurements cover prepared operator execution. GPU uses graph replay with device timing events; input reset/cache eviction stay outside the measured graph. Python/framework wrappers are lazy, opt-in through host_call, and are not normal benchmark output. Keep all algorithm-required kernels and state updates inside the operator.

## 数值正确

正确指结果落在作者合同允许的范围内，不要求和某个参照逐位相同。浮点输出以同输入的 FP64 结果为准计误差：先按 dtype 默认容差比较；不通过时，编译结果的误差不超过参照实现自身误差的 k 倍也算正确（PyTorch Dynamo `same()`）。整数、索引、布尔和特殊值核对精确值。只有严格档下正确舍入的单步运算、作者声明的求值顺序和检测禁用变换的语义探针才逐位核对。NaN 或 Inf 位置不同、写了不该写的元素，即使误差在容差内也是错误。判据和用法见 Bench 的数值文档。要求更严或更松，同样要给出处或在此判据下失败的用例。

完整判据见 [docs/numerics.md](docs/numerics.md)。
