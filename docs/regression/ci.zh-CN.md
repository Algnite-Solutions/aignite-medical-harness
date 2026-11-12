# 按需启动的 DGX 私有回归

私有回归只由 `workflow_dispatch` 启动，PR 更新与 main push 仍运行普通无密钥 CI，不会自动启动临床回归。执行位置为 DGX 的 Linux ARM64 runner，详细日志、镜像构建产物和运行结果保存在 DGX 本地 SSD。

## 如何启动

工作流合并到 main、DGX runner 安装就绪后，在 GitHub Actions 的 **Private regression → Run workflow** 中选择 main，填写：

- `pull_request`：待测的内部 PR 编号；`0` 表示测试这次 dispatch 选中的 main 提交。
- `suite`：`sample` 或 `full`，默认 sample。
- `benchmark`：`all`、`mimic-cdm` 或 `mimic-cxr`，任务必须在 site 配置中启用。

也可以从已登录 GitHub 的终端启动，例如只测试 #29 的 CXR sample：

```sh
gh workflow run regression.yml --ref main \
  -f pull_request=29 -f suite=sample -f benchmark=mimic-cxr
```

协调器始终使用可信 main 代码；另一个 checkout 只提供待测代码，供 Docker 构建和容器执行。PR 必须仍为 open、来自本仓库且以 main 为目标；通过 GitHub API 核验其 head 与实际检出的 SHA 一致，发生变化则失败，不测试不明版本。Check 写回实际被测提交。所有私有回归共用串行队列，不抢占已运行的任务。

## DGX 路径与职责

| 内容 | 位置 |
|---|---|
| Runner 用户与标签 | `aignitelab`；`self-hosted, Linux, ARM64, ama-dgx` |
| Python、runner、工作目录 | `/home/aignitelab/ama-ci-runtime/{venv,actions-runner,work}` |
| 每次详细运行产物 | `/home/aignitelab/ama-ci-runtime/runs/<run_id>-<run_attempt>` |
| root 管理的可信配置 | `/etc/ama/ci/{ci,site,execution,models,candidate}.json` |
| 私有凭据 | `/home/aignitelab/ama-ci-runtime/secrets/`，权限 0600 |
| NAS 示例根目录 | `/mnt/nas/data`，须按实际挂载与配置核对 |

DGX 使用 `aignitelab` 的 rootless Docker，通过 `/run/user/<uid>/docker.sock` 访问；不使用系统 Docker，也不操作共享模型容器。用户、Docker daemon 及物理 GPU 仍是共享资源，不能视为虚拟机隔离。运行前应与使用同一机器的同学协调资源。

工具候选的控制命令直接在 DGX 本机执行，不再从 Mac mini SSH 回 DGX。代码有变化时，候选 release 和 state 放在本次 run 私有目录，用独立名字和端口启动，完成后清理本次候选；工具无变化时校验管理员指定的 pinned 候选，不停止它。本机模式不向 NAS 发布临时 release，也不修改原始数据。NAS 镜像、标准答案、评分资源按原有白名单分开挂载，推理容器不能访问评分答案。

## 首次安装

以下操作从**已审阅的 checkout** 执行，不能运行未经审阅的 PR 安装脚本。工作流固定使用上表路径，安装时应使用脚本默认值。

1. 先确认 Linux ARM64、Python 3.11+、rootless Docker 和 GitHub CLI 已就绪。GitHub 账号须有本仓库 runner 注册权限；网络按管理员已有设置，不自动修改代理。
2. 以 `aignitelab` 运行 `bash scripts/setup_dgx_runner.sh`。脚本创建 SSD 上的独立环境，安装可信协调器依赖，校验官方 runner ARM64 下载包的 SHA-256 并注册 `ama-dgx`，不启动 listener。
3. 在权限 0700、不进 Git 的 staging 目录准备六个 JSON：`ci.json`、`site.json`、`execution.json`、`models.json`、`candidate.json`、`runner-env.json`。`ci.json` 可从 [DGX 模板](../../deploy/examples/ci-operator-dgx.json) 复制。模板里的图像/评分目录和 PINNED 都是占位符，必须替换。
4. 复用已审阅的 site、execution、models、candidate 配置，把 Mac 路径改成实际 DGX/NAS 路径；execution 的 `model_config_file` 指向 `/etc/ama/ci/models.json`。site 的 NAS 根目录必须与 ci 一致，显式配置 CDM/CXR 数据锁、资源白名单、预算、pinned 工具的 code/release SHA 及可访问的端口。不能只替换路径而省略 pinned 服务的部署与 readiness 校验。
5. `runner-env.json` 只包含 `DGX_API_KEY`、`AMA_STEP5_REAL_CDM_TOKEN` 两个凭据。不要把真实值放进命令行、Git 或日志。candidate 的 `token_env` 与对应名字一致。

将 `staging` 指向实际私有目录，先检查，再由管理员安装：

```sh
staging="$HOME/ama-ci-staging"
/home/aignitelab/ama-ci-runtime/venv/bin/python scripts/install_dgx_ci_config.py \
  --staging "$staging" --check-only
sudo /home/aignitelab/ama-ci-runtime/venv/bin/python scripts/install_dgx_ci_config.py \
  --staging "$staging"
sudo systemctl daemon-reload
sudo systemctl enable --now ama-ci.service
```

安装脚本只安装文件和服务定义，前两条不会启动回归。启动器核验 root 管理的配置、私有凭据权限、NAS CXR sample manifest 及 Docker 可访问性，预检失败则不启动 listener。服务常驻表示等待手动任务，不代表持续跑评测。查看 listener 状态用 `systemctl status ama-ci.service`；详细病例记录在本地 run 目录，GitHub Actions 仅显示脱敏汇总。首次切换时需确认旧 mini listener 空闲后由管理员停用；本脚本不删除旧任务或历史结果。

## 运行规则与结果

默认任务为 site 显式启用的 CDM interactive、CXR findings sample，各 100 例。当前可信协调器固定 `dgx-qwen36`、`qwen3.6`、内网 `http://10.214.105.106:8000/v1` 与 `qwen_chat_template`；thinking=true、temperature=0、max_tokens=8192、并发 4。sample 请求上限 600 秒，CDM 120 分钟、CXR 60 分钟、suite 210 分钟，workflow 240 分钟。

这些时限针对之前观察到的超时增加余量，不代表真实模型已通过。full 只能手动选择，使用独立数据锁和操作员预算，不能在数据缺失时退回 sample。可靠完成与医学表现分开报告：答错、已归因的输出格式问题单独统计；基础设施错误、模型传输失败、缺记录、取消与预算耗尽仍令 Check 失败。

详细病例、工具记录、原始 stderr 留在 DGX；GitHub 只上传重建的 `report.json`、`junit.xml`、`summary.md` 三个白名单聚合文件，保留 30 天。每次新运行清理本地 30 天前已完成的 run；长期没有任务时需管理员安排相同保留策略。运行中和未完成目录不会被自动删除。

协调器每 60 秒更新同一个 Check 的脱敏进度，阶段变化立即写本地 `public/progress.json`，包含任务、处理数量、运行中数量和耗时；不包含病例 ID、影像、报告或凭据。完整处理不等于诊断正确，也不等于验收通过。最终 Check 在评测收尾后完成。

手动结果不能用于自动 CD 提升，本工作流不再生成 push-main 的 acceptance artifact；独立发布流程仍需可信来源和部署契约审核。历史 workflow_run 记录的解析保留兼容，不代表仍启用自动回归。旧 Mac mini 安装脚本仅供旧环境维护，当前工作流不依赖它。

## 验证边界

本地合成测试覆盖手动 PR 身份校验、DGX 本机候选调用、NAS 不写入、安装配置及启动前检查；不会发起真实模型请求。工作流必须先经 review 合并到 main，再安装并验证真实 DGX runner 事件链。完成代码修改不表示已完成在线切换或临床回归验收。
