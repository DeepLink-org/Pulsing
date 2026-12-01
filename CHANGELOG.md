# Changelog

本文档记录 Pulsing 的版本范围和重要兼容性变化。本文档与仓库固定提交、发布说明和实际 wheel 验证结果配合使用。

## [0.1.7] - 2026-12-01

### Changed

- 统一里程碑 `v1.0alpha` 的版本同步：Python 包 `pulsing`、Rust workspace crate 与文档包 `pulsing-docs` 的版本号统一提升到 `0.1.7`。
- 自 `0.1.6` 以来没有功能性改动；本版本仅用于建立 `v1.0alpha` 标签并发布对应产物。

## [0.1.6] - 2026-11-30

### Fixed

- Windows 的 `abi3-py310` 构建不再链接 Python 3.11 才进入 stable ABI 的 buffer 符号；Windows tensor buffer 通过 Python `bytes()` 显式拷贝，Unix 保留现有零拷贝路径。
- CI 增加 Windows wheel 和 binary 构建，在合并前覆盖发布所用的编译与链接路径。

## [0.1.5] - 2026-11-30

### Changed

- Pulsing 的当前范围聚焦于面向 Python 的 Rust 分布式 Actor runtime，包括 mailbox、生命周期、监督、命名 Actor 发现、本地与远程请求/响应、单向调用和流式响应。
- 集群通信覆盖 HTTP/2、TLS、tensor-buffer transport，以及 Python subprocess、queue 和 pub/sub 集成。
- Agent mailbox 作为可选协作原型提供有界内存 mailbox、MCP 工具和可安装 skill；事件日志用于离线回放，不承诺重启后的 mailbox 恢复。
- `pulsing -- <程序>` 伴生启动方式支持外部 coding agent；模型运行时、登录和工具权限仍由外部程序负责。

### Removed from the bundled distribution

- Inference server、LLM client、Forge 工具、coding agent、桌面 GUI 和 benchmark 模块不再随当前包捆绑。应用可以基于公开 Actor API 自行实现这些能力。

### Compatibility notes

- Python 要求为 3.10 或更新版本。
- probing memtable 的 mmap 导出保留在 Unix 实现中；其他平台使用独立回退钩子，核心 Actor、集群、指标和 tracing 控制流程保持不变。
- 使用 RustPython CLI 的源码构建需要 Rust 1.93 或更新版本；其他构建路径沿用仓库的稳定 Rust 工具链说明。
- 多机部署仍需显式配置地址和 seed，并应在可信私网或 VPN 中使用；公开文档中的自动启动不等于无配置的互联网发现。
