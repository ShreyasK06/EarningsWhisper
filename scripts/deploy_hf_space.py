"""Deploy the backend to a Hugging Face Space (Docker SDK).

Uploads exactly what the Dockerfile copies, plus a Space README with the
front matter Spaces needs, and sets the LLM key as a Space secret.

    export HF_TOKEN=...            # a write token from huggingface.co/settings/tokens
    export ANTHROPIC_API_KEY=...   # the key the hosted backend will spend
    python scripts/deploy_hf_space.py --dry-run             # list what would upload
    python scripts/deploy_hf_space.py --space earnings-whisper-api

Tokens come from the environment and are never printed. The Space is public so
other people can reach it; abuse is bounded by api/guards.py (per-IP and daily
limits, reply cache) and by ANTHROPIC_BUDGET_USD (in-process, resets when the
Space restarts), so also set a spend limit in the Anthropic Console.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["Dockerfile", "requirements.txt", "config.py", "api", "src", "qdrant_data", "data/processed"]
SKIP_PARTS = {"__pycache__", "compare"}  # compare/ = local signal cache, not needed to serve
SKIP_NAMES = {".lock"}
SPACE_README = """---
title: Earnings Whisper API
emoji: 📈
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

FastAPI backend for [Earnings Whisper](https://github.com/ShreyasK06/EarningsWhisper):
grounded Q&A and cited trading signals over SEC 8-K earnings filings.
Endpoints: `POST /chat`, `GET /tickers`. Rate limited; this is a demo.
"""
VARIABLES = {  # non-secret runtime settings
    "LLM_BACKEND": "claude",
    "CLAUDE_MODEL": "claude-haiku-5-5",
    "CLAUDE_EFFORT": "low",
    "ANTHROPIC_BUDGET_USD": "3.0",
}


def files_to_upload() -> list[Path]:
    out = []
    for item in INCLUDE:
        p = ROOT / item
        if not p.exists():
            sys.exit(f"missing {item}: run from a checkout with the pre-built index")
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            rel = f.relative_to(ROOT)
            if f.is_file() and not (SKIP_PARTS & set(rel.parts)) and f.name not in SKIP_NAMES:
                out.append(rel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="earnings-whisper-api")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = files_to_upload()
    total = sum((ROOT / f).stat().st_size for f in files)
    print(f"{len(files)} files, {total / 1e6:.1f} MB")
    if args.dry_run:
        for f in files[:15]:
            print("  ", f)
        print("   ...")
        return

    token, key = os.environ.get("HF_TOKEN"), os.environ.get("ANTHROPIC_API_KEY")
    if not token:
        sys.exit("set HF_TOKEN in the environment first")
    if not key:
        print("note: ANTHROPIC_API_KEY not set; deploying without it. /chat will fail until you add "
              "it as a Space secret (Space settings -> Variables and secrets).")

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    ops = [CommitOperationAdd("README.md", SPACE_README.encode())]
    ops += [CommitOperationAdd(str(f), str(ROOT / f)) for f in files]
    api.create_commit(repo_id, ops, repo_type="space", commit_message="Deploy backend")
    if key:
        api.add_space_secret(repo_id, "ANTHROPIC_API_KEY", key)
    for k, v in VARIABLES.items():
        api.add_space_variable(repo_id, k, v)
    print(f"deployed: https://huggingface.co/spaces/{repo_id}")
    print(f"API base (once built): https://{user.lower()}-{args.space}.hf.space")


if __name__ == "__main__":
    main()
