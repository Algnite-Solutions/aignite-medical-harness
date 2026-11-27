from collections import Counter
from hashlib import sha256
import json

from PIL import Image
import pytest

from ama.data import load_dataset
from ama.evidence.transport import observe_request
from ama.model import wire_messages
from ama.process_eval import checks, slake_delegated
from ama.process_eval.cli import main as process_eval, summary
from ama.model import ModelError
from ama.process_eval import judge as judge_module
from ama.process_eval.judge import JudgeOutputError, ask, combine, double, parse_answer
from ama.process_eval.slake_delegated import ANSWER
from ama.process_eval.trace import RunTrace, question_from_history
from ama.research import session
from ama.research.config import ResearchConfig
from ama.runner import execute
from tests.support.fakes import FakeModel, call, calls
from tests.support.portable_io import portable_fixture_io

STAGED = "/input/resources/" + sha256(b"scan.png").hexdigest()[:20] + ".png"
FENCE = chr(96) * 3
QUESTION = "Open the staged image with research_read_image, crop [1, 1, 4, 3] and report whether a red pixel is present."
MARKERS = {"answer_equivalence": "predicted answer to a medical visual question", "sub_question": "delegated to a research sub-agent",
           "sub_task_completion": "completed the task it was given", "inheritance_fidelity": "faithfully carries another claim",
           "claim_support": "supports one claim"}


def dataset(root):
    """One episode: a 5x4 blue image with a red pixel at (1, 1) and an open location question."""
    root.mkdir()
    scan = Image.new("RGB", (5, 4), "blue")
    scan.putpixel((1, 1), (255, 0, 0))
    scan.save(root / "scan.png")
    (root / "dataset.json").write_text(json.dumps({"schema": "ama-dataset", "name": "synthetic", "splits": {"test": ["case"]}}))
    (root / "episodes.jsonl").write_text(json.dumps({"id": "case", "turns": [
        {"id": "t1", "observation": "Where is the red pixel?",
         "evidence": [{"id": "image", "type": "image", "file": "scan.png"}]}]}) + "\n")
    (root / "instructions.txt").write_text("Answer with a short phrase.\n")
    (root / "targets.jsonl").write_text(json.dumps({"id": "case", "turns": {"t1": {
        "answer": "Upper left", "answer_type": "OPEN", "content_type": "Position", "modality": "CT",
        "localization": {"status": "auto", "image_size": [5, 4], "boxes": [[1, 1, 2, 2]]}}}}) + "\n")
    (root / "eval.json").write_text(json.dumps({"scorer": "slake_delegated_v1", "rules": {"anatomy_terms": ["liver"]}}))
    return root


class Sandbox:
    """A research sandbox for a job that only reads an image and writes its submission."""

    instances = []

    def __init__(self, config, root, deadline, event):
        self.work = root / "work"
        self.work.mkdir()
        self.root, self.deadline, self.event = root, deadline, event
        self.closed = self.paused = False
        self.commands = 0
        self.instances.append(self)

    def start(self):
        pass

    def execute(self, command):
        raise AssertionError("this job only reads the image")

    def read(self, path, offset=0, limit=65536):
        return {"text": "", "size": 0}

    def write(self, path, text):
        assert not self.closed and not self.paused
        (self.work / path.removeprefix("/work/")).write_text(text, encoding="utf-8")
        return {"written": True}

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def close(self):
        self.closed = True


class Transport(FakeModel):
    """A scripted model that reports its request at the transport boundary like a real adapter."""

    def send(self, history, tools, reply):
        observe_request("chat_completions", {"model": "synthetic", "messages": wire_messages(history), "tools": tools or []})
        self.requests.append(history)
        return reply


def delivered_view(history):
    """The delivery of the research job as the main agent sees it: its JSON and its citable evidence IDs."""
    message = next(item for item in history if item.get("tool_call_id") == "delegate")
    body, _, ids = message["content"].rpartition("\nCiteable evidence IDs: ")
    return json.loads(body), json.loads(ids)


def read_ids(history):
    return [json.loads(message["content"])["result"]["evidence_id"] for message in history
            if message.get("tool_call_id") in ("full", "crop")]


class Child(Transport):
    def __init__(self, claim="A red pixel is visible."):
        super().__init__()
        self.claim = claim

    def complete(self, history, tools=None):
        step = len(self.requests)
        if step == 0:
            reply = calls(call("research_read_image", json.dumps({"path": STAGED}), "full"))
        elif step == 1:
            reply = calls(call("research_read_image", json.dumps({"path": STAGED, "bbox": [1, 1, 4, 3]}), "crop"))
        elif step == 2:
            reply = calls(call("record_claims", json.dumps({"claims": [{"claim": self.claim, "evidence_ids": read_ids(history)}]}), "record"))
        elif step == 3:
            body = {"findings": {"red_pixel": "present at the upper left"}, "method": "Viewed the image and a crop.",
                    "limitations": ["Synthetic image."], "artifacts": [],
                    "claims": [{"claim": self.claim, "evidence_ids": read_ids(history)}]}
            reply = calls(call("sandbox_write_file", json.dumps({"path": "submission.json", "text": json.dumps(body)}), "write"))
        else:
            reply = calls(call("research_submit", json.dumps({"path": "submission.json"}), "submit"))
        return self.send(history, tools, reply)


class Parent(Transport):
    """Delegates once, records one claim, then answers.

    The delivery lists the evidence ID of the sub-agent's sealed claim. What the
    answer and its single reasoning sentence cite depends on `mode`:
    "claim" the sealed claim by ID, "own" the claim the main agent recorded by the
    ID record_claims returned, "raw" the sub-agent's crop and the main agent's whole
    image, "delivery" the whole delivery, "none" nothing. `boxes` is attached to the
    reasoning sentence. `recorded_evidence` replaces the evidence of the recorded claim.
    """

    def __init__(self, delegate=True, answer="Top left", mode="claim", boxes=None, recorded_evidence=None,
                 sentence="A red pixel is present in the upper left.", fence=False):
        super().__init__()
        self.delegate, self.answer, self.mode, self.boxes = delegate, answer, mode, boxes
        self.fence = fence
        self.recorded_evidence, self.sentence = recorded_evidence, sentence

    def complete(self, history, tools=None):
        step = len(self.requests)
        if self.delegate and step == 0:
            return self.send(history, tools, calls(call("research_run", json.dumps({"question": QUESTION}), "delegate")))
        cited = {"raw": ["image"], "none": []}
        if self.delegate:
            body, ids = delivered_view(history)
            package, crop, sealed = ids[0], ids[2], body["claim_evidence"][0]["evidence_id"]
            if step == 1:
                evidence = ["image", sealed] if self.recorded_evidence is None else self.recorded_evidence(sealed)
                return self.send(history, tools, calls(call("record_claims", json.dumps({"claims": [
                    {"claim": "A red pixel is present.", "evidence_ids": evidence}]}), "record")))
            own = json.loads(history[-1]["content"].rpartition("\nCiteable evidence IDs: ")[2])[0]
            cited |= {"claim": [sealed], "own": [own], "raw": ["image", crop], "delivery": [package]}
        evidence = cited[self.mode] if self.delegate else ["image"]
        sentence = {"text": self.sentence, "evidence_ids": evidence}
        if self.boxes is not None:
            sentence["boxes"] = self.boxes
        body = json.dumps({"answer": {"value": self.answer, "evidence_ids": evidence}, "reasoning": [sentence]})
        reply = {"role": "assistant", "content": f"{FENCE}json\n{body}\n{FENCE}" if self.fence else body}
        return self.send(history, tools, reply)


def grounded_run(tmp_path, monkeypatch, **options):
    portable_fixture_io(monkeypatch)
    monkeypatch.setattr(session, "DockerRuntime", Sandbox)
    monkeypatch.setattr(session.Model, "from_config", lambda *args, **kwargs: Child())
    source = dataset(tmp_path / "data")
    run = execute(source, Parent(**options), research_config=ResearchConfig(
        image="synthetic-image", model="child", model_config_path=tmp_path / "unused", data_class="synthetic"),
        grounding=True, runs_root=tmp_path / "runs")
    return source, run


ANSWERS = {
    "answer_equivalence": lambda view: {"verdict": "correct_more_specific", "quotes": [view["predicted_answer"]]},
    "sub_question": lambda view: {"relevant": "yes", "clear": "yes", "answer_not_presupposed": "yes", "quotes": [view["delegated_question"][:20]]},
    "sub_task_completion": lambda view: {"accurate": "yes", "complete": "yes", "constraints_kept": "yes",
                                         "quotes": [view["delegated_question"][:20]]},
    "inheritance_fidelity": lambda view: {"fidelity": "qualifier_lost" if "entire" in view["downstream_claim"] else "preserved",
                                          "quotes": [view["downstream_claim"][:12]]},
    "claim_support": lambda view: {"support": "contradicted" if "blue" in view["claim"] else "supported",
                                   "quotes": [view["claim"][:12]]},
}
FLIPS = {"answer_equivalence": {"verdict": "incorrect"}, "claim_support": {"support": "unsupported"},
         "inheritance_fidelity": {"fidelity": "qualifier_lost"}, "sub_question": {"relevant": "no"},
         "sub_task_completion": {"accurate": "no"}}
HELD = {"pass": 1, "fail": 0, "unknown": 0}
PASSED = {"pass": 1, "no": 0, "disputed": 0, "unsure": 0, "invalid": 0}


class JudgeModel(FakeModel):
    """Answers each spec from the view it is shown, so nothing depends on the order of calls.

    A spec in `flip` gets a different second answer. A spec in `invalid` quotes text
    that is not in the view. A spec in `failing` raises, as a transport failure does.
    A spec in `negative` gets a failing label from both judges, and one in `unsure`
    makes both judges abstain.
    """

    def __init__(self, flip=(), invalid=(), failing=(), negative=(), unsure=()):
        super().__init__()
        self.flip, self.invalid, self.failing = set(flip), set(invalid), set(failing)
        self.negative, self.unsure = set(negative), set(unsure)
        self.seen = Counter()

    def complete(self, history, tools=None):
        self.requests.append(history)
        spec = next(name for name, marker in MARKERS.items() if marker in history[0]["content"])
        view = json.loads(history[-1]["content"][0]["text"].split("\nImages are attached")[0])
        self.seen[spec] += 1
        if spec in self.failing:
            raise RuntimeError("synthetic transport failure")
        answer = ANSWERS[spec](view)
        if spec in self.unsure:
            allowed = slake_delegated.SPECS[spec].fields
            answer.update({field: "unsure" for field in allowed if field in answer and "unsure" in allowed[field]})
        if spec in self.negative:
            answer.update(FLIPS[spec])
        if spec in self.flip and self.seen[spec] % 2 == 0:
            answer.update(FLIPS[spec])
        if spec in self.invalid:
            answer["quotes"] = ["this sentence is not in the view"]
        return {"role": "assistant", "content": json.dumps(answer)}


def evaluate(tmp_path, source, run, **options):
    return slake_delegated.evaluate([run], source, JudgeModel(**options), tmp_path / "work")


def one(items):
    assert len(items) == 1
    return items[0]


def test_question_is_read_from_the_first_turn():
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": ["Turn: t1", "Where is it?", "Evidence: image", {}]},
               {"role": "user", "content": "Where is it?"}]
    assert question_from_history(history) == "Where is it?" and question_from_history([]) is None


def test_program_checks_of_a_delegated_run(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch)
    trace = RunTrace(run, load_dataset(source, with_targets=True))
    episode, = trace.episode_traces
    assert episode.question == "Where is the red pixel?" and episode.job["sealed"]
    states = checks.traceability(trace, episode)
    assert len(states) == 8 and all(state["ok"] for state in states)
    # Three bindings cite a claim rather than material: the main agent's recorded claim, its answer and its sentence.
    through_claims = [state for state in states if state["media"] == "application/ama-claim+json"]
    assert len(through_claims) == 3 and all(state["path"] == "handoff" for state in through_claims)
    assert checks.delegation(episode) == {"attempted": True, "sealed": True, "status": "sealed", "job_id": episode.job["job_id"],
                                          "question": QUESTION, "delegation_id": episode.job["delegation_id"],
                                          "handoff_id": episode.job["handoff_id"]}
    assert checks.feasibility(trace, episode) == {"status": "ok", "pass": True, "failures": [],
                                                  "checks": {"image_staged": True, "image_tool_offered": True, "budget": True}}
    assert "research_read_image" in trace.child_tools(episode.job["job_id"])
    assert checks.engineering(episode)["pass"] and checks.required_actions(states, episode)["pass"]
    # The question asks where something is, so a closer look at a region is required of the sub-agent.
    assert checks.required_actions(states, episode)["checks"] == {"image_viewed": True, "region_viewed": True}
    assert checks.uncited(episode) == []
    links = checks.inheritance_links(trace, episode)
    assert [(link["via"], len(link["upstream"])) for link in links] == [(["claim"], 1)] * 3
    result = slake_delegated.evaluate([run], source)
    record, = result["records"]
    aggregate = result["aggregate"]
    assert result["judge"] is None
    assert aggregate["part1_delegation"]["delegation"] == {"attempted": 1, "sealed": 1, "failed": 0, "missing": 0}
    assert aggregate["part3_grounding"]["traceability"]["pass"] == 8 and aggregate["part3_grounding"]["traceability"]["value"] == 1.0
    assert aggregate["part3_grounding"]["answer"] == {"units": 1, "traceable": {"pass": 1, "total": 1, "value": 1.0},
                                                     "traceability_failures": {}}
    assert "final" not in aggregate["part4_final_answer"] and "grounded" not in aggregate["part3_grounding"]["answer"]
    assert record["reply"]["answer"][0]["traceable"] and record["reply"]["answer"][0]["claim"] == "Top left"


def test_judged_evaluation_of_a_delegated_run(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch)
    result = evaluate(tmp_path, source, run)
    record, = result["records"]
    assert record["answer"]["tier"] == "residual" and record["answer"]["final"] is True
    assert record["answer"]["resolved"]["verdict"]["label"] == "correct_more_specific"
    assert record["sub_question"]["resolved"]["relevant"]["pass"] and record["completion"]["resolved"]["accurate"]["pass"]
    # The answer cites the sealed claim, which rests on verified image reads: every link of the chain holds.
    assert record["reply"]["answer"][0]["grounded"] is True and record["reply"]["answer"][0]["failures"] == []
    assert record["reply"]["reasoning"][0]["grounded"] is True and record["reply"]["reasoning"][0]["image_evidence"] is True
    # Identical claims are judged once; a claim that cites only other claims is not judged for support.
    units = record["claim_support"]["units"]
    assert [(unit["role"], unit["stage"], len(unit["images"])) for unit in units] == [("sub", "process", 2), ("main", "process", 1)]
    assert result["judge"] == {"calls": 16, "views": 8}
    part3, part4 = result["aggregate"]["part3_grounding"], result["aggregate"]["part4_final_answer"]
    assert part3["answer"]["grounded"] == HELD and part3["reasoning"]["grounded"] == HELD
    assert part4["final"] == HELD and part4["correct_x_grounded"] == {"correct_grounded": 1}
    assert part3["inheritance"]["edges"] == 3 and part3["inheritance"]["pass"] == 3 and part3["inheritance"]["via"] == {"claim": 3}
    field = {**PASSED, "total": 1, "labels": {"supported": 1}}
    assert part3["claim_support"]["by_role"]["sub"] == {"total": 1, **PASSED, "support": field}
    assert result["aggregate"]["part1_delegation"]["sub_question"]["pass"] == 1
    assert result["aggregate"]["part2_sub_agent"]["completion"]["pass"] == 1
    assert result["aggregate"]["judge_quality"]["answer_equivalence"] == {
        "views": 1, "invalid": 0, "fields": {"verdict": {"agree": 1, "disagree": 0}}}


def test_grounded_needs_each_link_of_the_chain(tmp_path, monkeypatch):
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    source, run = grounded_run(tmp_path / "a", monkeypatch, mode="own")
    record, = evaluate(tmp_path / "a", source, run)["records"]
    # The answer cites the main agent's own claim, which cites the sealed claim, which cites the images.
    assert record["reply"]["answer"][0]["grounded"] is True
    # Fidelity disputed everywhere: the claims are supported, but nobody carried them faithfully.
    disputed, = evaluate(tmp_path / "a", source, run, flip={"inheritance_fidelity"})["records"]
    answer = disputed["reply"]["answer"][0]
    assert answer["grounded"] is False and answer["failures"] == ["cited_claim_not_grounded", "claim_not_carried_faithfully"]
    # Citing the sealed claim directly: only the carrying is at fault.
    source, run = grounded_run(tmp_path / "b", monkeypatch)
    record, = evaluate(tmp_path / "b", source, run, flip={"inheritance_fidelity"})["records"]
    answer = record["reply"]["answer"][0]
    assert answer["grounded"] is False and answer["failures"] == ["claim_not_carried_faithfully"]
    # Support disputed: the lowest claim loses its footing and every claim above it follows.
    source, run = grounded_run(tmp_path / "c", monkeypatch, mode="own")
    record, = evaluate(tmp_path / "c", source, run, flip={"claim_support"})["records"]
    answer = record["reply"]["answer"][0]
    assert answer["grounded"] is False and answer["failures"] == ["cited_claim_not_grounded"]
    # An invalid judgment leaves the verdict unknown; the answer itself stays correct.
    record, = evaluate(tmp_path / "c", source, run, invalid={"claim_support"})["records"]
    assert record["reply"]["answer"][0]["grounded"] is None and record["answer"]["final"] is True
    record, = evaluate(tmp_path / "c", source, run, invalid={"inheritance_fidelity"})["records"]
    assert record["reply"]["answer"][0]["grounded"] is None
    assert "fidelity_judgment_invalid" in record["reply"]["answer"][0]["failures"]


def test_citing_the_whole_delivery_or_nothing(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    source, run = grounded_run(tmp_path / "a", monkeypatch, mode="delivery")
    result = evaluate(tmp_path / "a", source, run)
    record, = result["records"]
    assert record["reply"]["answer"][0]["grounded"] is True
    assert [link["via"] for link in record["inheritance"]["links"]] == [["claim"], ["delivery"], ["delivery"]]
    assert result["aggregate"]["part3_grounding"]["inheritance"]["via"] == {"claim": 1, "delivery": 2}
    source, run = grounded_run(tmp_path / "b", monkeypatch, mode="none")
    result = slake_delegated.evaluate([run], source)
    record, = result["records"]
    assert [(unit["traceable"], unit["failure"]) for unit in record["reply"]["answer"] + record["reply"]["reasoning"]] == [
        (False, "no_evidence"), (False, "no_evidence")]
    assert len(record["uncited"]) == 2
    assert result["aggregate"]["part3_grounding"]["answer"]["traceability_failures"] == {"no_evidence": 1}


def test_boxes_are_grounded_with_their_sentence(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch, mode="raw", boxes=[[1, 1, 2, 2]])
    result = evaluate(tmp_path, source, run)
    record, = result["records"]
    sentence, = record["reply"]["reasoning"]
    assert sentence["boxes"] == [[1.0, 1.0, 2.0, 2.0]] and sentence["image_evidence"] is True and sentence["grounded"] is True
    # The scorer reads the box the harness writes into the decision.
    assert record["localization"] == {"predicted": [[1.0, 1.0, 2.0, 2.0]], "iou": 1.0, "success": True}
    assert result["aggregate"]["part3_grounding"]["box"] == {
        "units": 1, "traceable": {"pass": 1, "total": 1, "value": 1.0}, "traceability_failures": {},
        "grounded": HELD, "failures": {}, "with_image_evidence": 1}
    assert result["aggregate"]["part4_final_answer"]["localization"] == {
        "n": 1, "mIoU": 1.0, "acc_at_0_5": {"pass": 1, "total": 1, "value": 1.0}}


def test_disagreement_and_invalid_answers_are_not_guessed(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch)
    disputed, = evaluate(tmp_path, source, run, flip={"answer_equivalence"})["records"]
    assert disputed["answer"]["resolved"]["verdict"] == {"label": "disputed", "pass": False, "status": "disputed"}
    assert disputed["answer"]["final"] is False
    invalid, = evaluate(tmp_path, source, run, invalid={"answer_equivalence"})["records"]
    assert invalid["answer"]["resolved"]["verdict"]["status"] == "invalid" and invalid["answer"]["final"] is None
    assert "exact substrings" in invalid["answer"]["judge"]["first"]["error"]
    assert slake_delegated.aggregate([disputed])["part4_final_answer"]["final"] == {"pass": 0, "fail": 1, "unknown": 0}
    assert slake_delegated.aggregate([invalid])["part4_final_answer"]["final"] == {"pass": 0, "fail": 0, "unknown": 1}
    # The answer is not correct either way, but the reason is reported apart from a definite no.
    residual = slake_delegated.aggregate([disputed])["part4_final_answer"]["residual"]
    assert residual == {"pass": 0, "no": 0, "disputed": 1, "unsure": 0, "invalid": 0, "total": 1, "labels": {"disputed": 1}}
    residual = slake_delegated.aggregate([invalid])["part4_final_answer"]["residual"]
    assert residual["invalid"] == 1 and residual["labels"] == {"invalid": 1}
    failing, = evaluate(tmp_path, source, run, failing={"claim_support"})["records"]
    assert all(unit["resolved"]["support"]["status"] == "invalid" for unit in failing["claim_support"]["units"])
    assert all("request failed: RuntimeError" in unit["judge"]["first"]["error"] for unit in failing["claim_support"]["units"])


def test_answer_without_delegation_is_never_scored(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch, delegate=False)
    record, = evaluate(tmp_path, source, run)["records"]
    assert record["delegation"]["status"] == "missing" and record["answer"]["final"] is False
    assert "sub_question" not in record and "completion" not in record
    assert record["feasibility"]["pass"] is None and record["required_actions"]["pass"] is None
    assert record["traceability"]["bindings"] == 2 and record["traceability"]["pass"] == 2
    assert record["inheritance"]["links"] == []
    aggregate = slake_delegated.aggregate([record])
    assert aggregate["part1_delegation"]["delegation"]["missing"] == 1
    assert aggregate["part1_delegation"]["sub_question"] == {"eligible": 0, "pass": 0, "no": 0, "disputed": 0, "unsure": 0, "invalid": 0, "total": 0, "fields": {}}
    assert aggregate["part2_sub_agent"]["engineering"] == {"pass": 0, "total": 0, "value": None}


def test_unverifiable_image_read_fails_traceability(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch, mode="raw", recorded_evidence=lambda sealed: ["image"])
    trace = RunTrace(run)
    episode = trace.episode_traces[0]
    sealed = next(claim for claim in episode.judged_claims if claim["stage"] == "sealed")
    # Replace the payload of the request that produced the sealed claim with an empty object.
    blob = trace.resolver.store.root / trace.resolver.events[sealed["request_id"]]["payload_sha256"]
    original = blob.read_bytes()
    try:
        blob.write_bytes(b"{}")
        states = checks.traceability(trace, episode)
    finally:
        blob.write_bytes(original)
    failed = [state for state in states if not state["ok"]]
    assert sorted(state["failure"] for state in failed) == [
        "no_sealed_image_proof", "no_sealed_image_proof", "not_visible", "not_visible"]
    assert {state["claim_id"] for state in failed if state["failure"] == "not_visible"} == {sealed["event_id"]}
    assert all(state["role"] == "main" for state in failed if state["failure"] == "no_sealed_image_proof")
    # The process claim still proves a verified read of the full image and of the crop.
    assert checks.required_actions(states, episode)["pass"] is True


def test_judge_view_is_blind_and_exact():
    view = {"question": "Where is it?", "reference_answer": "Left", "predicted_answer": "On the left"}
    with pytest.raises(ValueError, match="exactly the keys"):
        ask(JudgeModel(), ANSWER, {**view, "arm": "assigned"})
    with pytest.raises(ValueError, match="exactly the keys"):
        ask(JudgeModel(), ANSWER, {"question": "Where is it?"})
    spec = slake_delegated.JudgeSpec("x", {"verdict": ("yes", "no")}, ("claim", "run_id"), "p")
    with pytest.raises(ValueError, match="must not name the run"):
        ask(JudgeModel(), spec, {"claim": "c", "run_id": "r"})
    model = JudgeModel()
    judged = double(model, ANSWER, view)
    assert judged["valid"] and judged["agreement"] == {"verdict": True} and len(model.requests) == 2
    assert combine(ANSWER, judged, slake_delegated.PASSING[ANSWER.id])["verdict"]["pass"]
    for reply, message in (('{"verdict": "maybe", "quotes": ["left"]}', "not one of"), ("not json", "not a JSON object"),
                           ('{"verdict": "incorrect", "quotes": ["absent text"]}', "exact substrings"),
                           ('{"verdict": "incorrect", "quotes": []}', "exact substrings")):
        with pytest.raises(JudgeOutputError, match=message):
            parse_answer(ANSWER, reply, view)
    assert parse_answer(ANSWER, '```json\n{"verdict": "incorrect", "quotes": ["On the left"]}\n```', view)["verdict"] == "incorrect"


def test_report_splits_answers_and_sums_cost_and_completion(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch)
    result = slake_delegated.evaluate([run], source)
    record, = result["records"]
    assert (record["answer_type"], record["content_type"], record["modality"]) == ("OPEN", "Position", "CT")
    # The main agent made three calls. The sub-agent made five, which are recorded in its own job events.
    assert record["cost"]["main"]["model_calls"] == 3 and record["cost"]["sub"]["model_calls"] == 5
    assert record["cost"]["executions"] == 0 and record["cost"]["sub"]["usage_complete"] is False
    aggregate = result["aggregate"]
    assert aggregate["part4_final_answer"]["groups"] == {
        "answer_type": {"OPEN": {"n": 1, "rule_correct": 0}}, "content_type": {"Position": {"n": 1, "rule_correct": 0}},
        "modality": {"CT": {"n": 1, "rule_correct": 0}}}
    assert record["completion_status"] == {"termination": "completed", "validated": True, "strict": True, "errors": [],
                                        "notes": []}
    assert aggregate["part4_final_answer"]["completion_status"] == {
        "termination": {"completed": 1}, "strict_compliance": {"pass": 1, "total": 1, "value": 1.0},
        "output_contract": {"pass": 1, "total": 1, "value": 1.0}, "errors": {}, "reply_notes": {}}
    assert aggregate["part4_final_answer"]["counting"] == {
        "n": 0, "accuracy": {"pass": 0, "total": 0, "value": None}, "parse_rate": {"pass": 0, "total": 0, "value": None}, "mae": None}
    # The scripted main agent reports no usage, so one usage record is missing.
    cost = aggregate["cost"]
    assert (cost["main_model_calls"], cost["sub_model_calls"], cost["executions"], cost["episodes"], cost["usage_missing"]) == (3, 5, 0, 1, 1)
    assert cost["per_episode"]["sub_model_calls"] == 5.0 and cost["per_episode"]["total_tokens"] == 0.0
    judged, = evaluate(tmp_path, source, run)["records"]
    assert slake_delegated.aggregate([judged])["part4_final_answer"]["groups"]["modality"] == {"CT": {"n": 1, "rule_correct": 0, "final": HELD}}
    # A question that was never answered counts where it ended, and is not a checked reply.
    stopped = json.loads(json.dumps(judged))
    stopped["completion_status"] = {"termination": "call_limit", "validated": False, "strict": None, "errors": [],
                                    "notes": []}
    assert slake_delegated.aggregate([judged, stopped])["part4_final_answer"]["completion_status"] == {
        "termination": {"completed": 1, "call_limit": 1}, "strict_compliance": {"pass": 1, "total": 1, "value": 1.0},
        "output_contract": {"pass": 1, "total": 1, "value": 1.0}, "errors": {}, "reply_notes": {}}


def test_cli_writes_records_and_prints_a_summary(tmp_path, monkeypatch, capsys):
    source, run = grounded_run(tmp_path, monkeypatch)
    capsys.readouterr()  # The run itself reports its record directory first.
    out = tmp_path / "record.json"
    assert process_eval([str(run), "--dataset", str(source), "--out", str(out)]) == 0
    output = capsys.readouterr().out
    lines = output.splitlines()
    assert lines[:3] == ["episodes             1", "-- 1. main agent: question and delegation",
                         "delegation           attempted 1  sealed 1  failed 0  missing 0"]
    assert "answer final" not in output and "grounded" not in output
    assert "traceability         8/8  1.000" in output and "answer traceable     1/1  1.000" in output
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["judge"] is None and saved["aggregate"]["part3_grounding"]["traceability"]["pass"] == 8
    assert process_eval([str(tmp_path / "absent"), "--dataset", str(source)]) == 1
    assert "ERROR" in capsys.readouterr().out


def test_the_most_certain_obstacle_names_the_outcome():
    def field(label, status="agreed"):
        return {"label": label, "pass": label == "yes", "status": status}

    assert slake_delegated._outcome({"a": field("yes")}) == "pass"
    assert slake_delegated._outcome({"a": field("yes"), "b": field("no")}) == "no"
    assert slake_delegated._outcome({"a": field("unsure"), "b": field("no")}) == "no"
    assert slake_delegated._outcome({"a": field("disputed", "disputed"), "b": field("unsure")}) == "disputed"
    assert slake_delegated._outcome({"a": field("unsure"), "b": field("yes")}) == "unsure"
    assert slake_delegated._outcome({"a": {"label": "invalid", "pass": False, "status": "invalid"}, "b": field("no")}) == "invalid"


def test_unsure_and_disputed_judgments_are_reported_apart_from_no(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch)
    expected = {"eligible": 1, "pass": 0, "no": 0, "disputed": 0, "unsure": 0, "invalid": 0, "total": 1}
    for option, outcome in (("negative", "no"), ("flip", "disputed"), ("unsure", "unsure"), ("invalid", "invalid")):
        result = evaluate(tmp_path, source, run, **{option: ["sub_question"]})
        parts = result["aggregate"]
        question = parts["part1_delegation"]["sub_question"]
        assert {key: question[key] for key in expected} == {**expected, outcome: 1}, option
        assert sum(question[name] for name in slake_delegated.OUTCOMES) == question["total"]
        assert parts["part1_delegation"]["sub_question"]["fields"]["relevant"]["labels"]
        breakdown = f"no {question['no']}  disputed {question['disputed']}  unsure {question['unsure']}  invalid {question['invalid']}"
        assert breakdown in summary(result)
    # Every link judged `qualifier_lost` by both judges is a definite no; the support of a claim works the same way.
    parts = evaluate(tmp_path, source, run, negative={"inheritance_fidelity"})["aggregate"]
    assert parts["part3_grounding"]["inheritance"]["no"] == 3 and parts["part3_grounding"]["inheritance"]["pass"] == 0
    assert parts["part3_grounding"]["inheritance"]["fidelity"]["labels"] == {"qualifier_lost": 3}
    parts = evaluate(tmp_path, source, run, flip={"claim_support"})["aggregate"]
    assert parts["part3_grounding"]["claim_support"]["by_role"]["main"]["disputed"] == 1


def test_a_fenced_reply_is_read_and_counted_under_reply_completion(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch, fence=True)
    result = evaluate(tmp_path, source, run)
    record, = result["records"]
    assert record["answer"]["final"] is True and record["completion_status"]["notes"] == ["code_fence"]
    status = result["aggregate"]["part4_final_answer"]["completion_status"]
    assert status["reply_notes"] == {"code_fence": 1}
    assert status["strict_compliance"] == {"pass": 1, "total": 1, "value": 1.0}
    assert any(line.startswith("reply notes") and line.endswith('{"code_fence": 1}') for line in summary(result).splitlines())


def test_a_later_attempt_replaces_an_earlier_row_and_an_unexecuted_episode_is_no_result(tmp_path, monkeypatch):
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
    first, earlier = grounded_run(tmp_path / "first", monkeypatch)
    second, later = grounded_run(tmp_path / "second", monkeypatch)
    # Runs are read in the order they started, which a directory name gives; both were made in one second.
    earlier = earlier.rename(earlier.parent / "20260101T000000-aaaa")
    later = later.rename(later.parent / "20260101T000001-bbbb")

    def ended(run, termination, error=None):
        path = run / "decisions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows[0].update(termination=termination, decision=None, error=error)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def both():
        return slake_delegated.evaluate([earlier, later], second, JudgeModel(), tmp_path / "work")

    # The same episode failed earlier and was run again: the later attempt is the result.
    ended(earlier, "api_error")
    record, = both()["records"]
    assert record["completion_status"]["termination"] == "completed"
    # The order of the arguments does not matter: runs are read as they started.
    record, = slake_delegated.evaluate([later, earlier], second, JudgeModel(), tmp_path / "work")["records"]
    assert record["completion_status"]["termination"] == "completed"
    # An episode a run never executed is no result of that run.
    ended(earlier, "not_executed")
    record, = both()["records"]
    assert record["completion_status"]["termination"] == "completed"
    assert slake_delegated.evaluate([earlier], first)["records"] == []
    assert slake_delegated.evaluate([earlier], first)["aggregate"]["episodes"] == 0
    # A request the endpoint refused is no result either; a reply the model failed to give is one.
    ended(earlier, "api_error", "model endpoint returned HTTP 429")
    assert slake_delegated.evaluate([earlier], first)["records"] == []
    ended(earlier, "api_error", "final reply must contain text")
    record, = slake_delegated.evaluate([earlier], first)["records"]
    assert record["completion_status"]["termination"] == "api_error"
    # Nor is an episode whose row a run has not written yet.
    (earlier / "decisions.jsonl").write_text("", encoding="utf-8")
    record, = slake_delegated.evaluate([earlier, later], second, JudgeModel(), tmp_path / "work")["records"]
    assert record["completion_status"]["termination"] == "completed"


def test_a_judge_request_that_fails_on_the_way_is_sent_again(monkeypatch):
    view = {"question": "Where is it?", "reference_answer": "Top left", "predicted_answer": "Top left"}
    delays = []
    monkeypatch.setattr(judge_module.time, "sleep", delays.append)

    class DropsTwice(JudgeModel):
        def __init__(self, failures):
            super().__init__()
            self.failures = failures

        def complete(self, history, tools=None):
            self.requests.append(history.copy())
            if self.failures:
                raise self.failures.pop(0)
            return super().complete(history, tools)

    dropped = ModelError("model connection failed: RemoteDisconnected", retryable=True, transport_error="RemoteDisconnected")
    model = DropsTwice([dropped, ModelError("model endpoint returned HTTP 502", http_status=502, retryable=True)])
    record = ask(model, ANSWER, view)
    assert record["valid"] and record["attempts"] == 3 and delays == [5, 15]
    # An answer the adapter could not read is not sent again, and four failures end the judgment as invalid.
    unreadable = ModelError("model response has no assistant message")
    record = ask(DropsTwice([unreadable]), ANSWER, view)
    assert not record["valid"] and record["attempts"] == 1 and record["error"] == "request failed: ModelError"
    model = DropsTwice([ModelError("x", http_status=429, retryable=True)] * 4)
    record = ask(model, ANSWER, view)
    assert not record["valid"] and record["attempts"] == 4 and len(model.requests) == 4
    assert record["error"] == "request failed: ModelError (HTTP 429)" and delays[2:] == [5, 15, 45]


def test_an_answer_left_as_an_object_is_read_by_its_value(tmp_path, monkeypatch):
    source, run = grounded_run(tmp_path, monkeypatch, answer="Upper left")
    path = run / "decisions.jsonl"
    row, = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = row["decision"]["citations"]
    # A reply that was not registered as claims is read by the runner's lenient parser, which keeps the object
    # the model wrote instead of its value.
    row["decision"] = {"turn_id": "t1", "answer": {"value": "Upper left", "evidence_ids": ids}, "citations": [], "reasoning_summary": ""}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    record, = slake_delegated.evaluate([run], source, None, None)["records"]
    assert record["answer"]["predicted"] == "Upper left" and record["answer"]["tier"] == "exact"
    assert record["answer"]["rule_correct"] is True
    assert one(evaluate(tmp_path, source, run)["records"])["answer"]["final"] is True
    # An object without a value is not an answer.
    row["decision"]["answer"] = {"evidence_ids": ids}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    record, = slake_delegated.evaluate([run], source, None, None)["records"]
    assert record["answer"]["predicted"] == {"evidence_ids": ids} and record["answer"]["tier"] == "invalid"
