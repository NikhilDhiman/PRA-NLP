Prerequisites
Each collaborator needs:
- Their own copy of the repository, including scripts/arc_env.sh and scripts/local/reward_smoke.py.
- An installed Conda environment named pra_env.
- Access to the ml4science allocation, or another valid ARC account.
arc_env.sh must point to their environment and storage paths. All scripts use $USER for scratch paths.

1. Request a GPU from an ARC login node
interact \
    --account=ml4science \
    --partition=a100_normal_q \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=4 \
    --gres=gpu:1 \
    --mem=32G \
    --time=01:00:00

Wait for the compute-node shell. Keep this terminal open.

2. Configure the project
cd /home/$USER/Projects/Side_Projects/PRA-NLP/original_pra
source scripts/arc_env.sh

Check:
which python
nvcc --version
echo "$HF_HOME"

3. Start the reward-model server in terminal 1
pra_python -m vllm.entrypoints.openai.api_server \
    --model process-reward-agents/qwen3-4b-pra-reward-v1.0 \
    --host 127.0.0.1 \
    --port 8400 \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.5 \
    --enforce-eager

The first run downloads the checkpoint. Wait for: 
"Application startup complete."

Leave this terminal running. It is the server and will not return to a prompt while serving requests.

4. Open terminal 2 on the same compute node
Verify hostname, to check you are indeed on the same compute node but just on a different interactive terminal.

5. Check the server from terminal 2:
curl --max-time 10 -sS -o /dev/null -w 'HTTP %{http_code}\n' \
    http://127.0.0.1:8400/health

    Expected : HTTP 200

Also check the checkpoint:
curl --max-time 10 -sS http://127.0.0.1:8400/v1/models
    Expected : process-reward-agents/qwen3-4b-pra-reward-v1.0

6. Run the reward client:
In terminal 2, go to your repository and configure it:
cd /home/$USER/Projects/Side_Projects/PRA-NLP/original_pra
source scripts/arc_env.sh

Compare correct and incorrect reasoning with the repository’s five-token budget:
pra_python scripts/local/reward_smoke.py \
    --case both --max-tokens 5

Repeat with a three-token budget:
pra_python scripts/local/reward_smoke.py \
    --case both --max-tokens 3

7. Stop and release resources:
Press Ctrl+C in terminal 1 to stop the server.
scancel JOB_ID

8. To run the policy_smoke.py, you need only 1 terminal:
pra_python scripts/local/policy_smoke.py
    Expected output:
        MODEL RESPONSE:
        The capital of France is Paris.