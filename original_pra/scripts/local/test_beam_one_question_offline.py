"""Exercise the real beam controller with external model/retrieval calls stubbed.

Run in a fresh Python process. No torch, transformers, vLLM, or FAISS is loaded.
All generated files live in a temporary directory, printed on success.
"""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
calls = {"policy": 0, "init": 0, "retrieve": 0, "reward": []}
policy_constructor_kwargs = []


class Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages)


class SamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Policy:
    def __init__(self, **kwargs):
        policy_constructor_kwargs.append(kwargs)
        self.model_config = SimpleNamespace(seed=kwargs.get("seed", 0))

    def get_tokenizer(self):
        return Tokenizer()

    def generate(self, prompts, sampling_params):
        calls["policy"] += 1
        assert len(prompts) == 1 and sampling_params.n == 2
        step = 1 if calls["policy"] % 2 else 2
        if step == 2:
            assert "Step 1: High candidate" in prompts[0]
        high_stop_reason = f"\nStep {step + 1}:" if step == 1 else None
        # Low reward first: keeping the second candidate proves score-based pruning.
        return [SimpleNamespace(outputs=[
            SimpleNamespace(text=f"Step {step}: Low candidate; the answer is (B).",
                            finish_reason="stop", stop_reason=None),
            SimpleNamespace(text=f"Step {step}: High candidate; the answer is (A).",
                            finish_reason="stop", stop_reason=high_stop_reason),
        ])]


def get_retriever(**kwargs):
    calls["init"] += 1
    assert kwargs["sources"] == ["textbooks"]
    assert kwargs["index_path"] == str(fixture)


def retrieve(**kwargs):
    calls["retrieve"] += 1
    assert kwargs["allowed_sources"] == ["textbooks"]
    assert kwargs["topk"] == 5 and kwargs["rerank_topk"] == 2
    assert "Context:" in kwargs["queries"][0]
    return [["Offline evidence one.", "Offline evidence two."]]


def reward(messages, *args):
    prompt = messages[-1]["content"]
    assert "=== DOCUMENTS ===" in prompt and "Offline evidence one." in prompt
    score = 0.9 if prompt.rfind("High candidate") > prompt.rfind("Low candidate") else 0.1
    calls["reward"].append(score)
    # Use the real reward parser, including its fallback for decoded scores.
    return {"text": f"{score},0", "logprobs": {"tokens": [], "top_logprobs": []}}


if __name__ == "__main__":
    output = Path(tempfile.mkdtemp(prefix="pra-beam-offline-"))
    fixture = output / "stub_fixture"
    fixture.mkdir()
    # Placeholder files test preparation only; these are NOT a validated FAISS index.
    (fixture / "textbooks.index").write_text("offline placeholder")
    (fixture / "textbooks_texts.json").write_text("[]")
    (fixture / "inference_retrieval_result.json").write_text(json.dumps({
        "source": "textbooks", "retrieved_text": ["offline placeholder"]}))
    spec = importlib.util.spec_from_file_location("smoke_io", REPO / "scripts/local/beam_one_question_io.py")
    smoke_io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke_io)
    run_dir = output / "run"
    smoke_io.prepare(fixture, run_dir, REPO / "configs/inference/beam_one_question_smoke.yaml")

    stubs = {}
    for name, attributes in {
        "transformers": {"AutoTokenizer": Tokenizer},
        "vllm": {"LLM": Policy, "SamplingParams": SamplingParams},
        "pra.utils.retriever": {"get_retriever": get_retriever, "batch_retrieve": retrieve},
    }.items():
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        stubs[name] = stub

    with patch.dict(sys.modules, stubs), patch.dict(os.environ, {"RSM_LOG_DIR": ""}):
        from pra.inference import beam
        from pra.utils import stages_beam
        args = beam.parse_args(["--config", str(run_dir / "config.yaml")])
        assert args.policy_max_model_len == 4096
        assert args.sample_size == 1 and args.K_max == 10
        assert args.beam_width == 1 and args.beam_candidates == 2
        assert args.visible_gpus == "0,1" and args.retriever_device == "cuda:1"
        assert args.theta_dep == 0 and args.retriever_sources == "textbooks"
        with patch.object(stages_beam, "call_mu_phi", reward):
            beam.main(args)
        assert policy_constructor_kwargs[-1]["max_model_len"] == 4096
        assert "seed" not in policy_constructor_kwargs[-1]
        assert args.inference_seed is None
        assert args.resolved_inference_seed == 0
        first_summary = next((run_dir / "beam").glob("*/summary.json"))
        assert json.loads(first_summary.read_text())["args"]["resolved_inference_seed"] == 0

        baseline = beam.parse_args(["--config", str(REPO / "configs/inference/beam_qwen3_4b.yaml")])
        assert baseline.policy_max_model_len is None
        assert beam.parse_args(["--config", str(run_dir / "config.yaml"),
                                "--policy_max_model_len", "2048"]).policy_max_model_len == 2048
        for value in ("0", "-1", "1.5", "invalid"):
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                try:
                    beam.parse_args(["--policy_max_model_len", value])
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError(f"Accepted invalid CLI context limit: {value}")
            assert "--policy_max_model_len" in errors.getvalue()
            assert "positive integer" in errors.getvalue()
        for value in (0, -1, 1.5, True, "invalid"):
            invalid_config = output / "invalid_config.yaml"
            invalid_config.write_text(json.dumps({"policy_max_model_len": value}))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                try:
                    beam.parse_args(["--config", str(invalid_config)])
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError(f"Accepted invalid YAML context limit: {value}")
            assert "--policy_max_model_len" in errors.getvalue()
            assert "positive integer" in errors.getvalue()

    assert calls == {"policy": 2, "init": 1, "retrieve": 2, "reward": [0.1, 0.9, 0.1, 0.9]}, calls
    smoke_io.export_prediction(run_dir)
    prediction = json.loads((run_dir / "final_prediction.json").read_text())
    assert prediction["predicted_answer"] == "A"
    result = json.loads(Path(prediction["result_file"]).read_text())[0]
    assert len(result["all_beams"]) == 1
    assert result["all_beams"][0]["cumulative_score"] == 1.8
    assert len(result["steps"]) == 2
    assert all("High candidate" in step for step in result["steps"])
    history = [json.loads(line) for line in Path(prediction["trace_file"]).read_text().splitlines()]
    assert any(row["action"] == "search" and row["output"]["count"] == 2 for row in history)
    expansions = [row for row in history if row["action"] == "beam_expansion"]
    assert len(expansions) == 2
    expansion = expansions[0]
    assert expansion["num_candidates"] == 2 and expansion["num_beams_kept"] == 1
    assert expansion["reward_with_evidence"]
    assert [score[1] for score in expansion["all_candidate_scores"]] == [0.1, 0.9]

    # Exercise the full controller with the new setting omitted, as in old configs.
    legacy_config = json.loads((run_dir / "config.yaml").read_text())
    del legacy_config["policy_max_model_len"]
    legacy_config["trace_dir"] = str(output / "legacy_beam")
    legacy_config["inference_seed"] = 123
    legacy_path = output / "legacy_config.yaml"
    legacy_path.write_text(json.dumps(legacy_config))
    with patch.dict(sys.modules, stubs), patch.dict(os.environ, {"RSM_LOG_DIR": ""}):
        legacy_args = beam.parse_args(["--config", str(legacy_path)])
        assert legacy_args.policy_max_model_len is None
        assert beam.parse_args(["--config", str(legacy_path), "--inference_seed", "456"]).inference_seed == 456
        with patch.object(stages_beam, "call_mu_phi", reward):
            beam.main(legacy_args)
    assert len(policy_constructor_kwargs) == 2
    assert "max_model_len" not in policy_constructor_kwargs[-1]
    assert policy_constructor_kwargs[-1]["seed"] == 123
    summary_path = next((output / "legacy_beam").glob("*/summary.json"))
    assert json.loads(summary_path.read_text())["args"]["inference_seed"] == 123
    assert json.loads(summary_path.read_text())["args"]["resolved_inference_seed"] == 123
    assert calls == {
        "policy": 4,
        "init": 2,
        "retrieve": 4,
        "reward": [0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9],
    }, calls

    # Exercise the opt-in policy through the real controller and saved summary.
    archive_config = dict(legacy_config, beam_completed_policy="archive", trace_dir=str(output / "archive_beam"))
    archive_path = output / "archive_config.yaml"
    archive_path.write_text(json.dumps(archive_config))
    with patch.dict(sys.modules, stubs), patch.dict(os.environ, {"RSM_LOG_DIR": "", "PRA_TRACE_BEAM_CANDIDATES": "0"}):
        archive_args = beam.parse_args(["--config", str(archive_path)])
        with patch.object(stages_beam, "call_mu_phi", reward):
            beam.main(archive_args)
    archive_summary = next((output / "archive_beam").glob("*/summary.json"))
    assert json.loads(archive_summary.read_text())["args"]["beam_completed_policy"] == "archive"
    assert json.loads(archive_summary.read_text())["args"]["beam_candidate_tracing"] is False
    archive_results = json.loads(archive_summary.with_name("all_medqa_input_outputs.json").read_text())
    assert len(archive_results[0]["all_beams"]) == 1

    launcher = REPO / "scripts/slurm/inference/pra_beam_one_question.slurm"
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    for missing in ("textbooks.index", "textbooks_texts.json", "inference_retrieval_result.json"):
        broken = output / ("missing_" + missing)
        broken.mkdir()
        for name in ("textbooks.index", "textbooks_texts.json", "inference_retrieval_result.json"):
            if name != missing:
                (broken / name).write_text("placeholder")
        check = subprocess.run(["bash", str(launcher), str(broken)], capture_output=True, text=True)
        assert check.returncode == 2, check
        assert f"Missing or empty fixture file: {broken / missing}" in check.stderr
    assert not any(name in sys.modules for name in ("torch", "faiss"))
    print(f"OFFLINE_BEAM_SMOKE PASSED\nARTIFACTS {run_dir}\nCALLS {calls}")
