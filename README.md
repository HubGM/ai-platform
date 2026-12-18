# AI Platform

本仓库保存服务器上的平台脚本、工作流、ComfyUI 本地改动和文档。入口见 [ComfyUI 使用指南](docs/h3/COMFYUI.md) 和 [服务器硬件与性能](docs/server-hardware.md)。

H3 首帧推理的实测与复现见 [E1 四卡卡序](docs/h3/PERFORMANCE.md)、[E2 NCCL 与注意力](docs/h3/E2.md)、[E3 首次请求优化与 guard 模式](docs/h3/E3.md)、[E4 双卡 BF16 与在线 FP8](docs/h3/E4.md)、[E5 算子级分析](docs/h3/E5.md) 和 [E6 手写 Triton 融合算子](docs/h3/E6.md)。

- `bin/` 包含启动、状态查询和运维脚本。
- `workspace/` 包含 H3、分镜、ComfyUI 工作流及自定义节点、性能测试代码。
- `docs/` 包含操作说明和测试记录。

模型、运行环境、第三方可执行文件、未修改的 ComfyUI 主体、私人素材、登录凭据、输出和历史备份目录均未打包。换机时需另行准备依赖、模型和本地配置。部分脚本使用本机绝对路径。

## 保存修改

在项目根目录运行。以下示例提交一份文档，按需替换路径和提交说明。提交前检查暂存内容，避免加入敏感信息。

```bash
git status -sb
git add -- docs/server-hardware.md
git diff --cached
git commit -m "更新服务器硬件记录"
git push
```

## 查看和撤销

用 `git log --oneline --decorate -20` 查看最近版本，用 `git show 提交号` 检查具体改动。先保存手头的工作，确保工作区干净。

- 撤销一条普通提交时运行 `git revert 提交号`，确认后执行 `git push`。这会保留原有历史并新增撤销记录。冲突时可以用 `git revert --abort` 取消。
- 只恢复初始版本中的单个文件时，运行 `git restore --source=baseline -- docs/server-hardware.md`，再按上面步骤检查、提交和推送。
- 要单独查看首次快照，可运行 `git worktree add --detach ../ai-platform-baseline baseline`。该目录只包含 Git 跟踪的文件。
