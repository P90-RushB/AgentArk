"""Offline contracts for new evaluation recipes and generated Kaggle tasks."""
import ast
from hashlib import sha256
import importlib.util
import json
import math
import os
import re
import textwrap
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import yaml

from agent_ark.agent.agent_registry import configure_agent_environment, resolve_agent_type
from agent_ark.agent.simple_agent import SimpleRuntimeConfig


ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "benchmarks" / "kaggle"


def generator():
    spec = importlib.util.spec_from_file_location("kaggle_generator", KAGGLE / "generate_agentark_kaggle_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("filename", [
    "eval_seed1.example.yaml", "eval_seeds_1_n.example.yaml",
    "parallel_api_eval.example.yaml", "simple_agent.example.yaml",
    "simple_agent_litellm.example.yaml",
])
def test_new_evaluation_examples_enable_simple_native_tools(filename):
    cfg = yaml.safe_load((ROOT / "config" / "ark_env" / filename).read_text(encoding="utf-8"))
    for model in cfg["models"]:
        assert resolve_agent_type(model).name == "simple"
        assert model["simple_agent"]["tools"]["enabled"] is True
        assert model["simple_agent"]["tools"]["workspace_parent"].startswith("tmp/")
        budget = SimpleRuntimeConfig(**model["simple_agent"].get("context", {}))
        assert budget.output_reserve_tokens >= model["max_completion_tokens"]
        effective = configure_agent_environment(cfg["env_cfg"], model)
        assert effective["env_config_overrides"]["env_wrapper_cfg"]["context_manager"]["messages"]["return_mode"] == "delta"


def test_generated_task_uses_generic_simple_template_and_immutable_pin(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENTARK_KAGGLE_BACKEND", raising=False)
    monkeypatch.delenv("AGENTARK_KAGGLE_LITELLM_API", raising=False)
    monkeypatch.delenv("AGENTARK_KAGGLE_TOOL_CHOICE", raising=False)
    monkeypatch.delenv("AGENTARK_KAGGLE_TEMPERATURE", raising=False)
    module = generator()
    output = tmp_path / "robot_painting.py"
    pin = "a" * 40
    module.generate(task_name="RobotPainting", seed_start=2, seed_end=4, env_id=7,
                    output=output, wrapper_commit=pin)
    source = output.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert f'AGENTARK_COMMIT = "{pin}"' in source
    assert '"RobotPainting"' in source
    assert 'DEFAULT_SEED_START = 2' in source and 'DEFAULT_SEED_END = 4' in source
    assert 'DEFAULT_ENV_ID = 7' in source
    assert 'def agentark_robotpainting(llm)' in source
    assert 'agentark_robotpainting.run(kbench.llm)' in source
    assert '"agentark-robotpainting"' in source
    assert 'agent_type: simple' in source
    assert 'ENV_VERSION = "1.0.6"' in source
    assert 'HF_REVISION = "6a16c98e262abd760b09ef007a49118d0b1b0cb9"' in source
    assert 'ENV_ZIP_SHA256 = "f32061282f51bbc2ab36a4617d7af5eb6b4d349a944dd861171aba95c00ccdcc"' in source

    # Execute only the real config author, with no Kaggle import, downloads,
    # subprocesses, environment creation or model calls.
    names = {"_write_eval_config", "_selected_model_backend", "_selected_litellm_api", "_selected_tool_choice", "_selected_temperature"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"Path": Path, "os": os, "json": json, "math": math, "textwrap": textwrap, "Any": Any,
                 "Optional": __import__("typing").Optional, "_UNSET_TEMPERATURE": object(), "DEFAULT_TEMPERATURE": "default",
                 "AGENTARK_ROOT": tmp_path, "RESULT_PATH": tmp_path / "tmp" / "simple.jsonl",
                 "ENV_ROOT": tmp_path / "env", "MOD_PATH": tmp_path / "Mods", "CONFIG_PATH": tmp_path / "eval.yaml",
                 "DEFAULT_MODEL_BACKEND": "native", "DEFAULT_LITELLM_API": "auto", "DEFAULT_TOOL_CHOICE": None}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(output), "exec"), namespace)
    namespace["_write_eval_config"](task_name="RobotPainting", seed_start=2, seed_end=4, env_id=7,
                                   model="selected-model", base_url="https://proxy.example/genai",
                                   max_completion_tokens=30000)
    cfg = yaml.safe_load(namespace["CONFIG_PATH"].read_text(encoding="utf-8"))
    model = cfg["models"][0]
    assert model["agent_type"] == "simple"
    assert model["base_url"] == "https://proxy.example/openapi"
    assert model["simple_agent"]["tools"]["enabled"] is True
    assert model["simple_agent"]["tool_choice"] == "required"
    assert model["temperature"] == 1.0 and "reasoning_effort" not in model
    assert model["simple_agent"]["context"]["output_reserve_tokens"] == 30000
    assert model["simple_agent"]["context"]["compaction_policy"] == "tool_rounds_v1"
    assert model["simple_agent"]["context"]["output_budget_policy"] == "separate_native_v1"
    assert model["simple_agent"]["context"]["round_budget_policy"] == "visible_v1"
    assert model["simple_agent"]["context"]["max_protocol_output_bytes"] == 1048576
    assert model["simple_agent"]["tools"]["limits"] == {"max_model_rounds": 16, "max_calls": 32}
    budget = SimpleRuntimeConfig(**model["simple_agent"]["context"])
    assert budget.summary_input_tokens + budget.summary_output_tokens <= budget.max_context_tokens
    assert budget.summary_input_characters == budget.max_context_characters
    assert cfg["eval"]["group_seeds"] == {"start": 2, "end": 4}


@pytest.mark.parametrize("pin", ["main", "54ab7cb", "a" * 39, "g" * 40])
def test_generator_rejects_moving_or_invalid_pin(tmp_path, pin):
    with pytest.raises(ValueError, match="immutable"):
        generator().generate(task_name="RobotPainting", seed_start=1, seed_end=2, env_id=0,
                             output=tmp_path / "out.py", wrapper_commit=pin)


def test_generator_protects_existing_benchmark_and_validates_identifiers(tmp_path):
    output = tmp_path / "existing.py"
    output.write_text("historical benchmark", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generator().generate(task_name="RobotPainting", seed_start=1, seed_end=2, env_id=0, output=output)
    assert output.read_text(encoding="utf-8") == "historical benchmark"
    with pytest.raises(ValueError, match="identifier"):
        generator().generate(task_name='bad"name', seed_start=1, seed_end=2, env_id=0,
                             output=tmp_path / "out.py")


def test_native_notebook_keeps_its_published_bytes_and_wrapper_pin():
    raw = (KAGGLE / "new-benchmark-task-f8fdd.ipynb").read_bytes()
    # Git may materialize this frozen text file with CRLF on Windows.
    assert sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == "d44f410405d0e83c96afeca340867a4b19eb66ff4690488b5a3df2e019b4a86c"
    notebook = json.loads(raw)
    source = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert 'AGENTARK_COMMIT = "b37efe0b692b29a16c42e31b19aecbd3472271cf"' in source
    assert "DEFAULT_MODEL_BACKEND" not in source
    ast.parse(source)


def test_historical_native_generated_task_keeps_its_published_bytes():
    raw = (KAGGLE / "agentark_marble_stop_seeds_1_10.py").read_bytes()
    assert sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == "764e42f00907ee8bbf8d97a0a2916a12d9c94de54adfa2f6d0b7a706a7d7e91a"
    assert b'AGENTARK_COMMIT = "3cc987164c591f7548a542de334d1e9dab7de725"' in raw


def test_fresh_generator_backend_defaults_share_published_compaction_budget_revision():
    module = generator()
    assert module.DEFAULT_WRAPPER_COMMIT == module.DEFAULT_LITELLM_WRAPPER_COMMIT == "5343aa7557591dce6d3b0a5bf733821ec577d5e8"
    for backend in ("native", "litellm"):
        source = module._backend_template(backend, None)
        assert f'AGENTARK_COMMIT = "{module.DEFAULT_WRAPPER_COMMIT}"' in source
        assert "compaction_policy: tool_rounds_v1" in source
        assert "output_budget_policy: separate_native_v1" in source
        assert "round_budget_policy: visible_v1" in source
        assert "max_protocol_output_bytes: 1048576" in source
        assert "legacy_v1:" in source
        assert "max_model_rounds: 16" in source and "max_calls: 32" in source


def test_litellm_notebook_is_generated_from_shared_template_and_published_backend_pin():
    module = generator()
    pin = module.DEFAULT_LITELLM_WRAPPER_COMMIT
    assert isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{40}", pin)
    assert pin == module.DEFAULT_WRAPPER_COMMIT == "5343aa7557591dce6d3b0a5bf733821ec577d5e8"
    notebook = json.loads((KAGGLE / "agentark_litellm_task.ipynb").read_text(encoding="utf-8"))
    assert notebook == module.build_litellm_notebook()
    source = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert f'AGENTARK_COMMIT = "{pin}"' in source
    assert 'DEFAULT_MODEL_BACKEND = "litellm"' in source
    assert 'DEFAULT_TOOL_CHOICE = None' in source
    assert 'DEFAULT_LITELLM_API = "auto"' in source
    assert 'DEFAULT_TEMPERATURE = "default"' in source
    assert "_is_kaggle_astra" not in source and "claude-opus" not in source
    assert "_simple_litellm_seeds_" in source and '"/tmp/agentark_kaggle_litellm_work"' in source
    assert '}-litellm-auto-api"' in source
    assert 'DEFAULT_SEED_START = 1' in source and 'DEFAULT_SEED_END = 10' in source
    assert '"MarbleStop"' in source and '"DoorSpin3Turns"' not in source
    assert all(cell["execution_count"] is None and not cell["outputs"] for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert "DoorSpin3Turns" in "".join(notebook["cells"][0]["source"])
    introduction = "".join(notebook["cells"][0]["source"])
    assert "model tool round budget exhausted" in introduction
    assert "round_budget_policy: visible_v1" in introduction
    assert "round_budget_policy: legacy_v1" in introduction
    assert "ignoring the final-round hint still hits" in introduction
    assert "summary requests do not consume" in introduction
    assert "wrapper pin and core defaults\nare unchanged" not in introduction
    ast.parse(source)


def test_generator_backend_defaults_keep_native_and_separate_litellm_outputs(tmp_path):
    module = generator()
    module.ROOT = tmp_path
    module.DEFAULT_LITELLM_WRAPPER_COMMIT = "a" * 40
    native = module.generate(task_name="Snake", seed_start=1, seed_end=2, env_id=0, output=None)
    historical = tmp_path / "agentark_snake_litellm.py"
    historical.write_text("historical LiteLLM conditions", encoding="utf-8")
    optional = module.generate(task_name="Snake", seed_start=1, seed_end=2, env_id=0, output=None, backend="litellm")
    assert historical.read_text(encoding="utf-8") == "historical LiteLLM conditions"
    assert native.name == "agentark_snake.py" and optional.name == "agentark_snake_litellm_auto_api.py"
    native_source, optional_source = native.read_text(), optional.read_text()
    assert f'AGENTARK_COMMIT = "{module.DEFAULT_WRAPPER_COMMIT}"' in native_source
    assert 'DEFAULT_MODEL_BACKEND = "native"' in native_source
    assert f'AGENTARK_COMMIT = "{"a" * 40}"' in optional_source
    assert 'DEFAULT_MODEL_BACKEND = "litellm"' in optional_source
    assert 'def agentark_snake_litellm_auto_api(llm)' in optional_source
    assert 'agentark_snake_litellm_auto_api.run(kbench.llm)' in optional_source
    assert '"agentark-snake-litellm-auto-api"' in optional_source
    assert '_simple_litellm_seeds_' in optional_source
    assert 'return float(summary["mean_score_reward"])' in optional_source
    custom = module.generate(task_name="Snake", seed_start=1, seed_end=2, env_id=0,
                             output=tmp_path / "custom.py", backend="litellm")
    assert custom.name == "custom.py"
    assert 'def agentark_snake_litellm_auto_api(llm)' in custom.read_text(encoding="utf-8")


def test_litellm_generation_requires_a_published_pin_without_native_fallback(tmp_path):
    module = generator()
    module.DEFAULT_LITELLM_WRAPPER_COMMIT = None
    output = tmp_path / "optional.py"
    with pytest.raises(ValueError, match="awaits publication"):
        module.generate(task_name="Snake", seed_start=1, seed_end=2, env_id=0, output=output, backend="litellm")
    assert not output.exists()
    # An explicitly supplied immutable pin also makes rendering reproducible
    # without changing the generator's native default or creating a checkout.
    notebook = module.build_litellm_notebook(wrapper_commit="a" * 40)
    source = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert f'AGENTARK_COMMIT = "{"a" * 40}"' in source
    assert 'DEFAULT_MODEL_BACKEND = "litellm"' in source
    assert 'return float(summary["normalized_mean_score_reward"])' in source
    ast.parse(source)


@pytest.mark.parametrize("notebook, expected_score", [(False, 20.0), (True, 0.2), ("litellm", 0.2)])
def test_kaggle_entry_points_preserve_their_score_metrics(tmp_path, monkeypatch, notebook, expected_score):
    if notebook:
        filename = "agentark_litellm_task.ipynb" if notebook == "litellm" else "new-benchmark-task-f8fdd.ipynb"
        data = json.loads((KAGGLE / filename).read_text(encoding="utf-8"))
        source = "\n\n".join("".join(cell["source"]) for cell in data["cells"] if cell["cell_type"] == "code")
    else:
        source = (KAGGLE / "agentark_simple_task_template.py").read_text(encoding="utf-8")
    names = {"_dedupe_results_by_seed", "_score_value", "_result_seed", "_results_summary", "agentark_task_seeds_1_10"}
    functions = [deepcopy(node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    rows = [{"status": "ok", "requested_group_seed": index, "score_reward": score}
            for index, score in [(1, 10.0), (2, 30.0)]]
    for key in ("TASK_NAME", "TASK_SCORE_SCALE_MIN", "TASK_SCORE_SCALE_MAX", "SEED_START", "SEED_END", "EVAL_ATTEMPTS", "MAX_COMPLETION_TOKENS", "ENV_ID"):
        monkeypatch.delenv("AGENTARK_KAGGLE_" + key, raising=False)
    summaries = []
    def assert_in(expected, actual, **kwargs):
        assert expected in actual
    namespace = {"Any": Any, "Dict": Dict, "List": List, "os": os, "time": __import__("time"),
                 "AGENTARK_COMMIT": "a" * 40, "ENV_VERSION": "1.0.6", "HF_REVISION": "b" * 40,
                 "TASK_ARTIFACT": {}, "RESULT_PATH": tmp_path / "results.jsonl", "EXPORTED_AGENTARK_LOG_PATH": tmp_path / "agent.log",
                 "EXPORTED_SUMMARY_PATH": tmp_path / "summary.json", "DEFAULT_TASK_NAME": "Task", "DEFAULT_TASK_SCORE_SCALE_MIN": 0,
                 "DEFAULT_TASK_SCORE_SCALE_MAX": 100, "DEFAULT_SEED_START": 1, "DEFAULT_SEED_END": 2,
                 "DEFAULT_EVAL_ATTEMPTS": 3, "DEFAULT_MAX_COMPLETION_TOKENS": 30000, "DEFAULT_ENV_ID": 0,
                 "_should_run_full_eval": lambda: True, "_require_model_proxy_env": lambda: ("https://proxy.example", "unused", "model"),
                 "_install_and_configure_agentark": lambda: {}, "_download_task": lambda task: task,
                 "_selected_model_backend": lambda: "litellm" if notebook == "litellm" else "native",
                 "_selected_litellm_api": lambda model: "responses",
                 "_run_agentark_eval": lambda *args, **kwargs: rows, "_export_result_jsonl": lambda rows: "results.jsonl",
                 "_export_summary_json": summaries.append, "kbench": SimpleNamespace(assertions=SimpleNamespace(assert_in=assert_in))}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "kaggle_scoring", "exec"), namespace)
    assert namespace["agentark_task_seeds_1_10"](None) == expected_score
    assert summaries[-1]["mean_score_reward"] == 20.0
    assert summaries[-1]["normalized_mean_score_reward"] == 0.2


def test_colab_model_list_explicitly_keeps_simple_tools():
    notebook = json.loads((ROOT / "docs/tutorials/03_online_evaluation_tutorial.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "conf.models = [model_config]" in "".join(cell["source"]))
    ast.parse(source)
    assert '"agent_type": "simple"' in source
    assert '"tools": {"enabled": True' in source
