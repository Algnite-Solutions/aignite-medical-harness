"""Synthetic runner datasets and recorded-output helpers."""
import json

def write_dataset(root, episodes, targets=None, splits=None):
    (root / "dataset.json").write_text(json.dumps({"schema": "ama-dataset", "name": "test",
                                                  "splits": splits or {"all": [e["id"] for e in episodes]}}))
    (root / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in episodes) + "\n")
    if targets is not None:
        (root / "targets.jsonl").write_text("\n".join(json.dumps(t) for t in targets) + "\n")
    return root

def example():
    return {"id": "ep", "turns": [
        {"id": "t1", "observation": "History", "evidence": [{"id": "hpi", "text": "pain"}]},
        {"id": "t2", "observation": "Labs", "evidence": [{"id": "lab", "type": "lab", "text": "WBC 14"}]},
    ]}


def dataset(tmp_path, two=False):
    root = tmp_path / "data"
    root.mkdir()
    episodes = [example()]
    if two:
        other = example()
        other["id"] = "other"
        episodes.append(other)
    write_dataset(root, episodes, targets=[{"id": ep["id"], "turns": {
        t["id"]: {"answer": {"caption": "reference", "cuis": ["C1"]}, "required_evidence": [t["evidence"][0]["id"]]}
        for t in ep["turns"]}} for ep in episodes])
    (root / "instructions.txt").write_text("TASK: describe the observations.")
    (root / "eval.json").write_text('{"scorer":"rocov2"}')
    (root / "provenance.jsonl").write_text("PRIVATE")
    return root

def rows(path, file="decisions.jsonl"):
    return [json.loads(line) for line in (path / file).read_text().splitlines()]

def messages(path, episode_id="ep"):
    return json.loads((path / "messages.json").read_text())[episode_id]

def raw_reply(path, row):
    return messages(path, row["episode_id"])[row["message_range"][1] - 1]["content"]


def answer(turn):
    return json.dumps({'turn_id': turn, 'answer': None, 'citations': [], 'reasoning_summary': 'Insufficient evidence.'})
