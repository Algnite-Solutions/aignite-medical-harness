# GPU 空闲占卡守护

三台机器均运行独立后台进程，不依赖本机聊天、浏览器或GPT定时任务。

| workflow | SSH | GPU | 守护PID（安装时） |
|---|---|---|---|
| 63360322 | 50607 | 4 × H20-3e | 460047 |
| 63450194 | 50951 | 4 × L20X | 12053 |
| 63430098 | 65457 | 4 × H20-3e | 19966 |

当前PID须从机器上的文件核验，实例被回收或重建后需要重新配置身份和部署守护。

每15秒检查一次本机全部分配GPU。所有GPU的利用率持续采样为0满1800秒，并且没有模型请求/排队、模型加载、训练或未知GPU计算进程，才启动已有 `/ossfs/workspace/gpu_load_test.py`。任一GPU非0、读数失败或采样间隔超过45秒都会重置计时。正在正常占卡时保留原进程；若占卡进程仍在但全机持续0满30分钟，则先停止失效占卡再检查并恢复。

检测到真实模型请求或加载、训练等任务时，停止经脚本路径及进程启动时间核验的占卡及其后代，保留模型服务。无法确认状态时停止占卡并记录原因。GPU显存占用、模型常驻不等于实际推理。实例和GPU UUID须与安装配置完全一致，否则守护不会强行占卡。

远端统一路径：

```text
/root/gpu-idle-guard/gpu_idle_guard.py
/root/gpu-idle-guard/config.json
/root/gpu-idle-guard/status.json
/root/gpu-idle-guard/watchdog.pid.json
/root/gpu-idle-guard/watchdog.log
```

`config.json` 固定30分钟门槛、15秒周期、当前主机/GPU UUID、8000–8003的负载接口、占卡Python和额外PID文件。守护后台脱离SSH运行，采用单实例文件锁；日志轮转，最多约8MiB。占卡启动日志另按日期保存。手工停止守护时，先按PID文件核验进程命令，再发送SIGTERM；停止守护本身不会杀掉占卡或模型。

只读检查，不改变占卡：

```bash
/root/venvs/sglang/bin/python /root/gpu-idle-guard/gpu_idle_guard.py \
  --config /root/gpu-idle-guard/config.json --once
cat /root/gpu-idle-guard/status.json
tail /root/gpu-idle-guard/watchdog.log
```

源码为本仓库 `scripts/gpu_idle_guard.py`。自动测试覆盖1800秒边界、非零重置、实际任务阻止启动、已有占卡、采样缺口、异常读数、进程归属及实际任务让位分支。30分钟计时用虚拟时钟测试；生产门槛始终为1800秒，未缩短。上线后已实查三台均识别正在运行的VLM请求、占卡PID为空。

## 当前推理池

三台共12个Qwen3.5-9B TP1副本：本地8000–8003、38000–38003、48000–48003。全720例直接VLM实验已在独立执行修订中切换为8病例并行、64请求总上限、每副本最多8请求；官方Thinking采样、每例8次回答与13项指标不变。切换前128例结果的SHA均保持不变，原始冻结配置和数据保留；硬件与路由变化记录在实验的 `execution_revisions/twelve_replicas_20261027_171624/`，不能声称全部结果由同一硬件配置生成。
