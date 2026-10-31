# 阶段 7：验收驱动的 tools 共享环境提升

`ama deployment promote` / `rollback` 管理一个固定的 tools Compose project 和端口。
`reconcile --once` 是 Spark 独立 operator 的单次轮询入口，可由 systemd timer 定期调用。
模型服务不参与发布，harness 仍按评测任务启动独立容器。

实现及离线测试不等于真实环境已提升。目前三任务 DGX 基线没有全部通过，不能用于共享提升。

## 自动路径与信任边界

1. 默认分支上的受信 CI coordinator 收到 CI 的 `workflow_run`，从源 run 的确切 SHA 导出 harness。
2. 全部配置启用任务的 sample 完整通过后，上传 `ama-main-acceptance` artifact，恰含 `acceptance.json` 和 `report.json`。
3. Spark 的独立 operator 轮询 GitHub 当前 main，查找对应成功 coordinator。
4. 使用单独 GitHub 只读凭据核验 coordinator 的 workflow path、event、main SHA、attempt 与成功状态；再核验 receipt 指向的源 CI 为当前 main 的成功 push。
5. 下载该 coordinator 的 artifact，核验 GitHub 提供的 archive SHA-256，以及两个文件的原始字节。API、digest 或身份不可得时停止。
6. 核对 operator 保存的 site 原始字节摘要和启用任务集合；报告不能自行缩减任务。报告必须为 sample、完整 passed、无取消/预算停止、无重评估和恢复。逐任务指纹及源码 SHA 必须匹配。
7. 将报告中的 tools release、candidate manifest、image ID、协议、schema 与数据注册绑定到本机实际候选，再检查 NAS archive、注册数据及镜像身份。工具可复用较早代码版本，但必须是本次 main 确实验收的同一版本。

PR、旧 main、部分通过、缺失任务、未验证本地 JSON、错误 image/data/protocol 均不能提升。
排空病例后、真正停止共享容器前再次查询当前 main，避免等待期间 main 已更新而提升旧提交。

operator 使用 `/etc/ama/cd.json` 与 `/etc/ama/regression-site.json`；文件及目录要求 root 所有、不可被 group/other 写入。
site 文件必须与 CI 使用的配置原始字节一致。CD 只读取其中启用集合，不在 Spark 重新解析 mini 的 NAS 挂载路径。
GitHub token 和共享 tools token 从 `/etc/ama/cd.env` 交给独立服务进程，不进入 PR 容器。
源码来自已安装的受信 `/opt/ama-operator`，不能从 PR checkout 设置 PYTHONPATH。

这不是强制代码审查机制，也不替代分支保护：当前 main 中的内部代码属于信任边界。
具备 Docker daemon 权限的账户拥有较高主机权限；root 所有的配置和独立进程用于收窄凭据暴露面，不能声称同一 Docker 主机提供了抵御恶意内部代码的完整隔离。

## 共享切换与回退

- `state-dir` 必须由 operator 所有，权限 0700。互斥锁阻止同时提升/回退。
- 共享端点来自独立配置，不沿用候选端口。每个版本保存自己的 exact Compose/server/readiness 与候选配置。
- 维护控制仅在 tools 容器的窄 `/control` 挂载：operator 写入 nonce，服务拒绝**新**病例会话，已有会话仍能完成工具调用与清理。
- 服务回报同 nonce、会话数 0、无清理错误后才重建共享 tools。普通 tool token 没有 drain/resume HTTP 权限。
- 旧镜像不支持控制能力时预检阻塞，不强杀活动会话。等待超时保留旧服务、撤销本次维护标记。
- 新容器通过实际 image/Compose 身份、Docker health 与鉴权协议探针后才更新 current/previous 并开放新会话。
- 失败自动恢复 previous 的 exact image/config/data，不重新构建或选择 latest。恢复也失败则保留 failed 和维护状态，需要 operator 排查，不宣称回退成功。
- 健康检查成功后原子更新无密钥 `state/client.json`，绑定稳定端点与实际版本；切换失败恢复旧描述文件。维护标记撤销前消费者不得开始新任务。
- 相同 runtime image/release/config/data 已健康部署时为 `unchanged`；存在未解决维护状态时不得返回成功。

主机断电或进程被 SIGKILL 不能保证自动回退已执行。检查 `last-operation.json`、维护标记和 current/previous 后再恢复；不以过期锁文件证明环境健康。
原 NAS 注册及 release archive 必须保持可读、不可变，上一版本才能精确恢复。

## 部署入口

示例配置：[shared.example.json](../../deploy/shared.example.json)。按部署网络选择专用 bind host/端口；默认仅 loopback。
候选目录由 CI 保留为 `<candidates_directory>/<candidate_name>/config.json` 和 `state/`。
receipt 仅提供受限逻辑名称，不能指定任意主机路径。成功 main 候选需保留供 operator 验证；PR/失败候选按 CI 清理策略释放。

```sh
ama deployment reconcile --config /etc/ama/cd.json --state-dir /var/lib/ama/shared --once

ama deployment promote --config /etc/ama/cd.json --state-dir /var/lib/ama/shared \
  --receipt /private/accepted/acceptance.json --report /private/accepted/report.json \
  --candidate-config /home/xsuper/ama-ci-runtime/candidates/candidate-ci-123-1/config.json \
  --candidate-state /home/xsuper/ama-ci-runtime/candidates/candidate-ci-123-1/state

ama deployment rollback --config /etc/ama/cd.json --state-dir /var/lib/ama/shared
```

模板：[service](../../deploy/systemd/ama-tools-cd.service)、[timer](../../deploy/systemd/ama-tools-cd.timer)。
在 Spark 安装受信 operator、复用现有 xsuper 账户、配置 GitHub Actions/Contents 只读权限、Docker 与 NAS 权限后，由运维安装并启用 timer。
缺少当前 main 验收时返回 `waiting / not_run`，不会触碰共享服务。timer 从自身上次结束后计时，避免长操作互相叠加。
私有配置、凭据、详细状态和候选数据不上传 GitHub；artifact 只含脱敏汇总与身份摘要。
