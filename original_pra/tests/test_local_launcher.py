"""Exercise launcher argument selection with stubbed server and client."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/local/inference/pra_beam_local.sh"


class LocalLauncherTest(unittest.TestCase):
    def test_reward_options_are_scoped_and_overridable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "bin"
            binary.mkdir()
            scripts = {
                "python": '#!/bin/bash\nif [ "$1" = -m ]; then printf "%s\\n" "$@" > "$TEST_SERVER_ARGS"; exec sleep 60; fi\nif [ "$#" = 2 ] && [ "$1" = - ]; then exit 0; fi\nexec "$TEST_PYTHON" "$@"\n',
                "curl": '#!/bin/bash\n[ -s "$TEST_SERVER_ARGS" ]\n',
                "pra-beam": '#!/bin/bash\nexit 0\n',
                "nvidia-smi": '#!/bin/bash\nexit 0\n',
            }
            for name, contents in scripts.items():
                path = binary / name
                path.write_text(contents)
                path.chmod(0o755)
            env = os.environ.copy()
            for name in ("PRA_REWARD_DTYPE", "PRA_REWARD_MAX_MODEL_LEN", "PRA_REWARD_GPU_MEMORY_UTILIZATION"):
                env.pop(name, None)
            env.update(PATH=f"{binary}:{env['PATH']}", TEST_PYTHON=sys.executable,
                       TEST_SERVER_ARGS=str(root / "server_args"), PRA_OUTPUT_ROOT=str(root / "output"),
                       VLLM_PORT="0")
            config = root / "config.yaml"
            smoke = {"reward_server_dtype": "bfloat16", "reward_server_max_model_len": 4096,
                     "reward_server_gpu_memory_utilization": 0.5}
            for name, settings, overrides, expected in (
                ("beam_one_question_smoke", smoke, {}, ["--dtype", "bfloat16", "--max-model-len", "4096", "--gpu-memory-utilization", "0.5"]),
                ("renamed_smoke", smoke, {}, ["--dtype", "bfloat16", "--max-model-len", "4096", "--gpu-memory-utilization", "0.5"]),
                ("beam_one_question_smoke", {}, {}, []),
                ("beam_qwen3_4b_test2pct", {}, {}, []),
                ("renamed_smoke", smoke, {"PRA_REWARD_DTYPE": "float16", "PRA_REWARD_MAX_MODEL_LEN": "8192", "PRA_REWARD_GPU_MEMORY_UTILIZATION": "0.7"}, ["--dtype", "float16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.7"]),
            ):
                config.write_text(json.dumps({"config_name": name, "reward_model_path": "stub", **settings}))
                (root / "server_args").unlink(missing_ok=True)
                proc = subprocess.run(["bash", str(LAUNCHER), str(config), "0,1,2"],
                                      env={**env, **overrides}, text=True, capture_output=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                args = (root / "server_args").read_text().splitlines()
                for flag in ("--dtype", "--max-model-len", "--gpu-memory-utilization"):
                    if flag in expected:
                        self.assertEqual(args[args.index(flag) + 1], expected[expected.index(flag) + 1])
                    else:
                        self.assertNotIn(flag, args)


if __name__ == "__main__":
    unittest.main()
