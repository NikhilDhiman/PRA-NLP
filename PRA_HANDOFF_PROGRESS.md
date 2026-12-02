
# PRA handoff progress log

### 27 November 2026

- Verified that Nikhil's checkout is clean on main at pilot commit 36324aa8142332a8366bd8d53f75f54e21420144. The local origin/main matches. GitHub DNS resolution prevented a live remote check.
- The default Python lacked PyYAML and FAISS. Switched to original_pra/.venv with its bin directory first on PATH. All 26 offline tests passed and git diff --check passed.
- Verified the pilot questions.jsonl SHA-256 and all eight evidence index and text file hashes against the handoff manifests.
- Found the four pinned inference snapshot directories in /data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub. All four cached main refs match the pilot revisions. Runtime model loading remains unverified.
- The session exposes no /dev/nvidia devices, nvidia-smi could not communicate with the driver, and ss reported a netlink permission error. The cumulative repeat is pending GPU and port preflight in a GPU-enabled session. Keep the original 512-token cap and seed 123, use a fresh output directory, and compare first-step candidate text and request order with the original cumulative run.
