"""Stability protocol and model-only arithmetic decoder regression tests."""

from dataclasses import asdict

import pytest

from stockpilot.rl.environment import Trace, encode, parse
from stockpilot.synthesis.graph import synthesize
from stockpilot.validation.codec import arithmetic, decode, encode_actions
from stockpilot.validation.data import normalized, scenario
from stockpilot.validation.report import audit, paired, validate_run


@pytest.mark.parametrize(
    "bad", ["1/0", "-1", "str(1)", "50000", "1+" * 12 + "1", "max(0,ab)", "target", "1 + 1"]
)
def test_closed_arithmetic(bad):
    with pytest.raises(ValueError):
        arithmetic(bad)
    raw = encode({"tool": "transfer", "source": "HZ", "qty": "=" + bad})
    assert decode(raw) == raw


def test_model_supplied_literals_only():
    assert arithmetic("min(50,137-12-50-7)") == 50
    assert arithmetic("max(0,110-128+3-1)") == 0
    assert (
        decode('{"tool":"finish","available":22,"shortage":0}')
        == '{"tool":"finish","available":22,"shortage":0}'
    )
    # No clipping an impossible negative transfer to a successful quantity.
    assert parse(decode('{"tool":"transfer","source":"HZ","qty":"=4-9"}'))["qty"] == -5


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_training_encoder_exact_action_and_heldout_guard(stage):
    row = synthesize(scenario("train", 3, stage, "recovery"), guided=False)
    t = normalized(Trace.load(row["reference"]))
    assert [parse(decode(x)) for x in encode_actions(t)] == [parse(x) for x in t.actions]
    t.task = scenario("eval", 3, stage, "direct")
    with pytest.raises(ValueError, match="held-out"):
        list(encode_actions(t))


def test_paired_bootstrap_preserves_family_and_requires_every_seed():
    rule = {"paired_stage_bootstrap": 1000, "lower_quantile": 0.025, "min_mean_difference": 0.05}
    stages = [v for v in range(1, 5) for _ in range(8)]
    control = [0] * 32
    success = [1] * 32
    report = paired([success, success, success], {"base": control}, stages, rule)
    assert report["stable"] and report["comparisons"]["base"]["interval"] == [1.0, 1.0]
    assert not paired([control, success, success], {"base": control}, stages, rule)["stable"]
    rare = [1] + [0] * 31
    rule["min_mean_difference"] = 0.0
    assert not paired([rare, rare, rare], {"base": control}, stages, rule)["stable"]


def test_tamper_detection(tmp_path):
    row = synthesize(scenario("dev", 0, 1, "direct"))
    t = Trace.load(row["reference"])
    item = {
        "trace": asdict(t),
        "family": row["family"],
        "stage": 1,
        "id": row["id"],
        "generated": [{"text": x, "tokens": 16} for x in t.actions],
    }
    item["generated"][0]["text"] = '{"tool":"finish"}'
    path = tmp_path / "log.jsonl"
    path.write_text(encode(item) + "\n")
    with pytest.raises(ValueError, match="Generation or task drift"):
        audit([row], path, 64)


def test_confirmatory_report_rejects_development_and_missing_comparators(tmp_path):
    from stockpilot.synthesis.export import digest

    plan = {
        "seeds": [1801, 2903, 4007],
        "controls": ["base", "v7"],
        "training": {"updates": 520},
        "study_digest": "frozen",
        "temperature": 0,
        "v7_sha256": "prior",
    }
    path = tmp_path / "protocol.json"
    path.write_text(encode(plan))
    design = {"seeds": plan["seeds"], "baselines": plan["controls"]}
    labels = [f"{arm}{seed}" for arm in ("native", "expr") for seed in plan["seeds"]]
    run = {
        "arms": {"base": "base", "v7": "prior", **{key: key for key in labels}},
        "training": {key: {"updates": 520} for key in labels},
        "split": "eval",
        "protocol": digest(path),
        "design": "frozen",
        "temperature": 0,
    }
    assert validate_run(design, run, path) == plan
    for altered in ({"split": "dev"}, {"protocol": "drift"}, {"arms": {"base": "base"}}, {"training": {}}):
        with pytest.raises(ValueError, match="unregistered"):
            validate_run(design, {**run, **altered}, path)


def test_training_resume_restores_optimizer_rng_and_log_prefix(tmp_path):
    torch = pytest.importorskip("torch")
    from stockpilot.validation.train import checkpoint, restore

    path = tmp_path / "progress.pt"
    log = tmp_path / "metrics.jsonl"
    weights = torch.nn.Parameter(torch.tensor([0.7, 0.3]))
    optimizer = torch.optim.AdamW([weights], lr=0.01)

    def update():
        optimizer.zero_grad()
        loss = (weights - torch.rand_like(weights)).square().sum()
        loss.backward()
        optimizer.step()

    with torch.random.fork_rng(devices=[]):
        update()
        log.write_text('{"step":1}\n')
        checkpoint(path, {"seed": 1}, [weights], optimizer, {"step": 1})
        update()
        expected = weights.detach().clone()
        log.write_text('{"step":1}\n{"ste')
        with pytest.raises(ValueError, match="setup changed"):
            restore(path, {"seed": 2}, [weights], optimizer)
        assert restore(path, {"seed": 1}, [weights], optimizer) == {"step": 1}
        assert log.read_text() == '{"step":1}\n'
        update()
        assert torch.equal(weights, expected)
