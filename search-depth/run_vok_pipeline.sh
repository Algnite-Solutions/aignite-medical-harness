#!/bin/bash
# 视觉修复后的公平对比补跑流水线（旧代码 v1 + 传输层重试）：
#   1) 补 40 题 search 缺的 24 题
#   2) 20 题 search 重跑 #1
#   3) 20 题 search 重跑 #2
# 每阶段前先探活：模型端点真实对话 + 嵌入端点真实向量，都通才起跑。
cd "$(dirname "$0")"
set -a; source ../.env; set +a   # VLLM_API_KEY 等

preflight() {
  python3 - "$1" <<'PYEOF'
import json, os, sys, time, urllib.request

def probe_model():
    key = os.environ.get("VLLM_API_KEY", "dummy")
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions",
        data=json.dumps({"model": "Qwen3.5-9B", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                         "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return bool(json.loads(r.read())["choices"])   # 能正常出 token 即视为存活

def probe_embed():
    req = urllib.request.Request("http://localhost:8100/v1/embeddings",
        data=json.dumps({"model": "all-MiniLM-L6-v2", "input": ["ping", "pong"]}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return len(json.loads(r.read())["data"]) == 2

for attempt in range(12):
    try:
        if probe_model() and probe_embed():
            print(f"[preflight {sys.argv[1]}] OK", flush=True)
            sys.exit(0)
    except Exception as e:
        print(f"[preflight {sys.argv[1]}] 第{attempt+1}次失败: {type(e).__name__} {e}", flush=True)
    time.sleep(10)
print(f"[preflight {sys.argv[1]}] 持续失败，放弃", flush=True)
sys.exit(1)
PYEOF
}

date
preflight stage1 || exit 1
echo "=== [1/3] 40题 search 缺失的 24 题 ==="
python consistency_select_v1.py --cases \
  mtvqa-10843 mtvqa-10848 mtvqa-10858 mtvqa-10864 mtvqa-10889 mtvqa-10903 \
  mtvqa-10918 mtvqa-10928 mtvqa-10945 mtvqa-10957 mtvqa-10972 mtvqa-10994 \
  mtvqa-11012 mtvqa-11043 mtvqa-11047 mtvqa-11098 mtvqa-11108 mtvqa-11172 \
  mtvqa-11212 mtvqa-11217 mtvqa-11256 mtvqa-11260 mtvqa-11267 mtvqa-11286 \
  > runs/n40v2_search_missing24.log 2>&1
date
preflight stage2 || exit 1
echo "=== [2/3] 20题 search 重跑 #1 ==="
python consistency_select_v1.py --limit 20 > runs/rep20_search_vok_1.log 2>&1
date
preflight stage3 || exit 1
echo "=== [3/3] 20题 search 重跑 #2 ==="
python consistency_select_v1.py --limit 20 > runs/rep20_search_vok_2.log 2>&1
date
echo "=== 全部完成 ==="
