# Yuke 仓库协作约定

## 项目边界

Yuke 是 Windows 上的离线语音命令工具：录制发音、匹配命令、发送按键或执行宏。识别链路必须保持本地运行，不引入联网识别、遥测或远程模板；保留现有可选更新检查。

开始工作前：

1. 运行 `git status --short`，保留所有已有未提交改动。
2. 阅读 [架构总览](docs/ARCHITECTURE.md)；修改识别链路时再读相关源码与测试。
3. 先确认调用方、状态所有者和时间单位，再做局部修改。

## 常用命令

```bat
cargo check --all-targets
cargo test --all-targets -- --test-threads=1
cargo build --release
powershell -ExecutionPolicy Bypass -File packaging/package_dist.ps1
```

- 使用 Rust stable（MSVC）。测试必须串行，部分测试会占用音频设备和临时目录。
- 两个测试需要真实环境而被忽略：桌面浮窗 smoke test、麦克风录音测试。
- UI 迭代使用 debug 构建；release 启用 fat LTO，构建较慢，适合阶段验收。
- 模型运行于 `<exe>/model/` 或 `yuke.pak`；不要假设模型已被编译进二进制。
- 打包脚本把 `assets/model/*.onnx` 与 `assets/silero_vad.onnx` 打进 `yuke.pak`，`onnxruntime*.dll` 取自 `packaging/redist/`。
- 开发调试可散装运行：`xcopy /E /I assets\model target\release\model` 与 `copy packaging\redist\*.dll target\release\`；`yuke.pak` 优先于散装 model。

## 代码边界

| 路径 | 职责 |
|---|---|
| `src/live.rs`、`src/audio/` | 采集、回声消除、录音与音频块 |
| `src/engine/gate.rs` | 门控编排、Veto、命令计划执行、宏实例 |
| `src/engine/plan.rs` | 配置到运行时命令计划的投影 |
| `src/engine/udkws_v2.rs`、`src/engine/udkws_v2/` | 前端、编码、核计数、身份匹配与发射 |
| `src/engine/nuclei_cache.rs` | 模板缓存契约与指纹 |
| `src/platform/` | 按键注入、提权、单实例与更新检查 |
| `src/ui.rs`、`src/ui/`、`src/hud/` | 设置界面与按键浮窗 |

修改约束：

- 先理解 16 kHz 采样、10 ms activity、10 ms mel hop、80 ms embedding 行之间的关系；不要混用帧号与秒。
- 识别热路径保持静态派发，避免新增锁、动态分配和跨模块循环依赖。
- 模板与在线路径必须使用相同的特征定义和 80 ms 行网格；改变前端参数后需要重新生成模板。
- 模板缓存接受“多核但无序列模板”的合法形状；不要重新引入相反假设。
- 行为不变的重构与功能修复分开；先补能区分行为的测试，再改实现。
- 源码注释使用英文，只解释隐藏约束、不变量或反直觉原因，不记录任务过程。
- 不做未点名的交互、兼容层、预留抽象或顺手的大范围清理。

## 验证

提交前至少运行：

```bat
cargo check --all-targets
cargo test --all-targets -- --test-threads=1
git diff --check
```

涉及识别核心时，先跑对应模块测试，再跑完整串行测试。 golden tests 是实时路径的行为基线，不能只凭编译通过判断识别未变。真实麦克风、按键注入和浮窗行为需要单独 smoke test。

## 分支与提交

- `main` 只用于发布；`dev` 用于集成；功能、修复和重构从 `dev` 切短分支。
- 不直接向 `main` 提交功能，不在 `main` 上做大范围重构。
- 不自动提交、合并、推送、打 tag 或发布；这些操作需要用户明确指示。
- 不使用 `reset --hard`、`clean`、force push 或跳过 hooks 绕过问题。
- 一个提交只做一件事，提交信息使用 `feat:`、`fix:`、`refactor:`、`test:`、`docs:` 等前缀。

## 发布

- 版本号写在 `Cargo.toml` 与 `Cargo.lock`（`name = "yuke"` 条目）两处，必须同步。
- 发布走 `release/x.y.z`：从 `main` 切出，`git merge --squash dev` 把 dev 的改动压成单个提交，再改版本号，走 PR 合入 `main`。
- 推送三段数字的 tag（如 `1.3.0`）触发 CI：构建、测试、打包并创建 GitHub Release。四段版本号不匹配 tag 规则，不会触发。
- 内置更新检查读取 `releases/latest`，Release 不能是 draft 或 pre-release，否则用户查不到更新。

## 隐私与合规

- 不提交 `UserData/`、`.qoder/`、`dist/`、真实录音、密钥、临时日志和个人路径。
- `REFACTOR_PROGRESS.md` 是本地排除文件，不要复制其内容进公开文档。
- 不删除模型许可与第三方归属；新增模型或素材必须更新 [ATTRIBUTIONS.md](ATTRIBUTIONS.md)。
- 公开文档描述可复现的项目行为，不包含开发机路径或身份信息。
