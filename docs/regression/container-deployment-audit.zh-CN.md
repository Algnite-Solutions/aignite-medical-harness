# 阶段4容器与NAS发布审计

日期：2026-10-28。阶段4的双镜像、NAS分发、手动隔离候选及挂载/生命周期门槛已通过，累计阶段1–4已实现。
完整脱敏身份与聚合证据见[审计JSON](container-deployment-audit.json)，操作入口见[部署说明](container-deployment.zh-CN.md)。
医学验收仍为`acceptance=not_run`；本次没有MedAI/DGX模型调用，也没有600条sample回归结果。

## 两个被验证提交

| 项目 | 记录 |
|---|---|
| 镜像源码SHA | `16df888b4dd00117d05918cc55ba5cf2c63e533f` |
| Compose部署配置SHA | `e397f36660c10eaa1af5d7f2da254e031d0d6e52` |
| 完整测试 | **375 passed in 6.63s**，包含真实HTTP loopback和实际Docker Compose解析测试 |
| main复核 | 2026-10-28仍为`98e3fff3fe088e3230654585a572779589f9bacf`；#14/#16/#17/#18/#21仍OPEN，未复制其实现 |
| 发布方式 | mini构建/导出 → NAS独立releases原子发布 → Spark只读验证/load；未使用registry |
| 当前候选 | 已显式stop，候选容器剩余0；发布包及私有操作记录保留 |

镜像使用16df888提交的源码构建。实际Compose运行发现tmpfs的YAML flow-list未引用，逗号被解析为多个挂载项；e397f36只修部署YAML并新增实际解析回归测试，没有修改镜像源码。
修复后的Compose与上述16df888镜像一起完成挂载验证；不把镜像SHA写成e397f36，也不将后续审计文档提交冒充已构建镜像。

## 镜像与可重复身份

四个镜像均实际完成目标平台构建、安装及console运行验证，运行时使用UID10001、只读root和禁网。
ARM64和AMD64是mini的Docker目标平台构建/运行验证；Spark实际导入与候选部署验证使用其ARM64平台。
表中摘要为缩写，完整image ID、archive大小及SHA256在审计JSON逐项登记。

| 角色 | 平台 | 构建/console验证 | Docker image ID | archive SHA256 |
|---|---|---|---|---|
| harness | linux/arm64 | passed / UID10001 / network=none | `e8b40011efb8…` | `727b978415e3…` |
| tools | linux/arm64 | passed / UID10001 / network=none | `585eb8032db7…` | `041f410d3a4d…` |
| harness | linux/amd64 | passed / UID10001 / network=none | `2c2529653274…` | `31c3564c1907…` |
| tools | linux/amd64 | passed / UID10001 / network=none | `9760deb1540f…` | `2073f8a06118…` |

| 身份 | 实际值 |
|---|---|
| release.json SHA256 | `d96f3637c3049152b994d5f4b78a054cc713242c954f2eb21a64fe5e1d7de62c` |
| context-manifest SHA256 | `4d97e7a262513da2ed8e0ac54c9cc8b4210168fa8ff432800bd9e620bbc9ac16` |
| Python基础镜像 | `python:3.12-slim-bookworm@sha256:6dd8b6dab6b3adc7812bab69eca5dbdc1a5cc690ad28306d234ffb4ef8ac9753` |
| build依赖锁SHA256 | `53615811dc1d1f22b94617262702e9d02d56d5d8a0a180227344c700fcddae60` |
| harness依赖锁SHA256 | `f62ea2c037a20ed1f664abd9159c79ee9a2a73031ad64e88af32bc066147a9cc` |
| tools依赖锁SHA256 | `3ad66eb7c85e2eb3e9ac63edc22ed85846131216caa404688c8fdf11a9a33445` |

context从已提交源码allowlist导出，数据/病例/图像/数据库/凭证/权重不进入构建上下文；依赖安装使用固定版本及分发包hash。
实际产物分别绑定Docker image ID和tar完整字节SHA，二者都不称registry manifest digest。本地tag未作为导入/部署的信任依据。

## NAS分发、初始化与候选

| 检查 | 实际证据 |
|---|---|
| NAS映射与发布 | 两端映射一致；全部源包与复制后目标包完整hash通过，同文件系统staging后原子发布完成 |
| 防覆盖 | 发布入口拒绝已有release；完整行为测试覆盖拒覆盖，发布包不修改医学数据目录 |
| Spark import | ARM64两角色archive hash与外部可信manifest SHA通过，load后实际image ID/平台/code/context/base/locks labels通过 |
| 错误manifest负探针 | 实际退出2、类别`release_manifest_identity_mismatch`，加载前阻断 |
| 工具初始化 | Spark的真实tools镜像、真实`mimic-cdm`适配器，显式初始化**合成100例**；未导入targets |
| 候选readiness | 独立candidate项目与端口；容器健康检查及host鉴权info/负endpoint探针通过 |
| mini跨主机访问 | 实际鉴权info与一次工具会话通过，版本/schema正确，清理通过，模型调用0 |
| 会话生命周期 | 两个session隔离、相同call_id不冲突、删除一个不影响另一、重启清除旧session，均通过 |
| 临时区/基准DB | tmpfs会话区清空，登记数据库字节在生命周期前后不变 |
| 容器边界 | 实际inspect只读root、UID10001、4个只读文件挂载、无targets、无Docker socket；512MiB内存、PIDs128及有界会话tmpfs生效 |
| 停止与共享服务 | 已显式stop；候选容器0、原5个服务仍运行，模型服务仍运行，没有共享切换 |

候选使用合成登记；原CDM open100仍未定位，不能将合成100例称为真实cohort ready。
mini到Spark的一次真实工具会话只验证容器网络/鉴权/协议和生命周期，不是医学模型验收。
候选失败状态、显式stop及按上一发布身份重新部署的入口已交付；未将其称为阶段7共享提升或共享回退实测。

## 真实NAS输入的推理/评分隔离

| 任务 | 实际输入可见性 | infer及其子进程 | 独立score |
|---|---|---|---|
| MIMIC-CXR sample | 100例，NAS只读引用 | targets不可访问 | 参考答案只读可访问 |
| PathVQA pr100 | 100题，NAS只读引用 | targets不可访问 | 参考答案只读可访问 |

两任务均使用修复后的Compose和已登记harness image ID，非root独立infer/score容器验证通过；没有复制NAS数据，没有模型调用。
此检查只证明挂载与进程权限边界，没有执行医学run→eval、没有计算分数，也不证明专用CI runner账户已注册/配置完成。
CDM使用独立合成工具登记，不以CXR/PathVQA的真实输入隔离证据替代原CDM cohort身份。

## 后续门槛

阶段5–7仍待交付。阶段5需验证模型能力、实测预算，并以原CDM open100、CXR findings100-v1和PathVQA pr100完成两个模型各三个任务、共600条真实sample及独立full验收。
原CDM full协议/锁仍需确认；不使用源2400例、重采样或合成数据替代，也不以两个已就绪任务缩减后报告全部通过。
ROCOv2/Symptom2Disease继续禁用，未合并检索/视觉专家实现未接入。
阶段6负责专用runner与内部CI；阶段7只消费实际main通过验收的候选身份进行共享提升/回退。
本次没有注册自动runner、没有启用自动回归、没有切换共享工具或模型服务，所有累计改动仍在同一#20，未合并。
