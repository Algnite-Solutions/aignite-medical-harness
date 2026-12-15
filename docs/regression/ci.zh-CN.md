# 按需启动的 DGX 私有回归

私有回归只由 `workflow_dispatch` 启动，PR 更新与 main push 仍运行普通无密钥 CI，不会自动启动临床回归。执行位置为 DGX 的 Linux ARM64 runner，详细日志、镜像构建产物和运行结果保存在 DGX 本地 SSD。

## 如何启动

在 GitHub Actions 的 **Private regression → Run workflow** 中选择 main。填写同仓库、以 main 为目标的 PR 编号，保留默认值 `0` 则测试当前 main。

手动回归固定运行 MIMIC-CDM OpenQA 的 100 例 sample。站点需要启用 `mimic-cdm`，并使用 `open-qa-primary-100-seed42-v2` 的输入、评分和工具数据。旧的 classification 数据不能复用。

```sh
gh workflow run regression.yml --ref main -f pull_request=0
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

## 从旧版 CDM 切换到 OpenQA

1. 按 [OpenQA 回归](../ama-evaluation.md#openqa-regression) 准备并校验 100 例。Runner 启动时检查 NAS 下的 `processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/manifest.json`。
2. 按[工具注册说明](remote-tools.zh-CN.md)从新数据锁构建独立的工具数据目录，更新 `candidate.json` 中的数据路径和注册摘要。保留旧目录以便回退。
3. 在 `site.json` 中启用 CDM，移除旧版分类任务的 scope，使用 NAS 的新绑定。`ci.json` 的输入白名单只需包含上述 sample 的 `inputs/`，评测白名单需要覆盖同级的 `evaluation/` 以及 NAS 下的 `processed/ama_benchmark/mimic_cdm/open_qa/`。禁止把后者挂载给推理容器。
4. 确认没有在跑的任务，备份配置后停止 runner。按下文更新运行环境（含 PyYAML）、启动脚本和配置，核对工具注册和健康状态后再启动 runner。

## 首次安装

安装由运维执行一次；仓库维护 [systemd 服务定义](../../deploy/ama-ci.service) 和每次启动的检查入口，不提供专门的下载器或配置安装程序。更新配置前，确认 runner 没有活动任务并已停止服务。

以 `aignitelab` 登录，从已审阅的项目目录准备独立环境。已有的环境和 runner 无需重装：

```sh
runtime="$HOME/ama-ci-runtime"
umask 077
mkdir -p "$runtime"/{actions-runner,secrets,runs}
python3 -m venv "$runtime/venv"
"$runtime/venv/bin/python" -m pip install '.[remote-tools]'
```

确认运行目录位于本地 SSD，rootless Docker 可用且已配置用户服务。按照 [GitHub 官方安装说明](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)，选择 Linux ARM64，将校验过的官方 runner 解压到 `$runtime/actions-runner`。仓库管理员提供一次性注册 token，在终端隐藏输入后注册；无需在 DGX 保存管理员的长期 GitHub token：

```sh
cd "$runtime/actions-runner"
read -rs -p 'Runner registration token: ' ACTIONS_RUNNER_INPUT_TOKEN
export ACTIONS_RUNNER_INPUT_TOKEN
./config.sh --unattended \
  --url https://github.com/Algnite-Solutions/aignite-medical-harness \
  --name ama-dgx --labels ama-dgx --work "$runtime/work"
unset ACTIONS_RUNNER_INPUT_TOKEN
```

在不进 Git、权限 0700 的私有 staging 目录准备 `ci.json`、`site.json`、`execution.json`、`models.json`、`candidate.json`、`runner-env.json` 和 `candidate.token`。[DGX 配置模板](../../deploy/examples/ci-operator-dgx.json) 中的图像、评分目录和 PINNED 都须替换。实际目录、数据锁、模型配置、预算、pinned 工具的 code/release SHA 及 readiness 必须核对。

启用 CDM OpenQA 时，私有 `models.json` 也要包含 [ama.json](../../ama.json) 中的 `dgx-qwen36-judge`。推理仍使用 `dgx-qwen36`。

`runner-env.json` 提供 `AMA_STEP5_REAL_CDM_TOKEN`，`candidate.token` 使用同一个工具 token。内网 `dgx-qwen36` 配置 `auth: none` 时可省略 `DGX_API_KEY`。凭据不写进命令行、Git 或日志。以 `aignitelab` 安装私有凭据：

```sh
staging="$runtime/staging-pr36"
install -m 600 "$staging/runner-env.json" "$runtime/secrets/runner-env.json"
install -m 600 "$staging/candidate.token" "$runtime/secrets/candidate.token"
```

管理员从终端复制配置和服务定义，以下路径按实际已审阅的 checkout 修改：

```sh
project=/home/aignitelab/projects/cwb/aignite-medical-harness
staging=/home/aignitelab/ama-ci-runtime/staging-pr36
sudo install -d -o root -g aignitelab -m 750 /etc/ama/ci
for name in ci site execution models candidate; do
  sudo install -o root -g aignitelab -m 640 \
    "$staging/$name.json" "/etc/ama/ci/$name.json"
done
sudo install -o root -g root -m 755 \
  "$project/scripts/start_dgx_ci.py" /etc/ama/ci/start_dgx_ci.py
sudo install -o root -g root -m 644 \
  "$project/deploy/ama-ci.service" /etc/systemd/system/ama-ci.service
sudo systemctl daemon-reload
```

预部署停在这里，runner 保持停止。工作流合并到 main 后，再执行 `sudo systemctl enable --now ama-ci.service`。启动器检查可信配置和凭据权限、NAS 清单及 rootless Docker；预检失败则不接单。listener 常驻等待手动任务，不代表持续评测。首次切换时确认旧 mini runner 空闲后由管理员停用，历史结果保留。

## 运行规则与结果

当前可信协调器固定 `dgx-qwen36`、`qwen3.6`、内网 `http://10.214.105.106:8000/v1` 与 `qwen_chat_template`；thinking=true、temperature=0、max_tokens=8192、并发 4。sample 请求上限 600 秒，CDM 120 分钟、suite 210 分钟，workflow 240 分钟。

这些时限针对之前观察到的超时增加余量，不代表真实模型已通过。可靠完成与医学表现分开报告：答错、已归因的输出格式问题单独统计；基础设施错误、模型传输失败、缺记录、取消与预算耗尽仍令 Check 失败。

详细病例、工具记录、原始 stderr 留在 DGX；GitHub 只上传重建的 `report.json`、`junit.xml`、`summary.md` 三个白名单聚合文件，保留 30 天。每次新运行清理本地 30 天前已完成的 run；长期没有任务时需管理员安排相同保留策略。运行中和未完成目录不会被自动删除。

协调器每 60 秒更新同一个 Check 的脱敏进度，阶段变化立即写本地 `public/progress.json`，包含任务、处理数量、运行中数量和耗时；不包含病例 ID、影像、报告或凭据。完整处理不等于诊断正确，也不等于验收通过。最终 Check 在评测收尾后完成。

手动结果不能用于自动 CD 提升，本工作流不再生成 push-main 的 acceptance artifact；独立发布流程仍需可信来源和部署契约审核。历史 workflow_run 记录的解析保留兼容，不代表仍启用自动回归。旧 Mac mini 安装脚本仅供旧环境维护，当前工作流不依赖它。

## 验证边界

默认测试覆盖手动 PR 身份校验、DGX 本机候选调用、只读数据访问和启动前检查，不调用真实模型。合并后需通过一次真实派发核验 runner 接单、OpenQA 评分和 Check 回传。
