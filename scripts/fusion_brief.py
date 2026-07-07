#!/usr/bin/env python3
"""Tool-free fusion brief for feeding into /plan (or any planning flow).

Bridges omp's credential vault to openfusion: it pulls live API keys via
`omp token <provider>` and injects them into openfusion's environment, then runs
an openfusion mixture-of-agents synthesis. Because the request carries no tools,
fusion actually engages (N panel samples + judge). The synthesized answer is
wrapped in a markdown brief for /plan to consume.

Usage:
    python scripts/fusion_brief.py "your design/research question" [out.md] [--max-tokens N]

Then plan against it:
    /plan @out.md  <your implementation request>

Requires: `openfusion` installed (pip install -e .) and `omp` on PATH.
"""
from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import shutil
import subprocess
import sys

# Maps omp provider id -> the env var name that openfusion.yaml's ${VAR} expects.
# Keep in sync with the placeholders in openfusion.yaml.
PROVIDER_ENV = {
    "zai": "ZAI_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "byteplus": "BYTEPLUS_API_KEY",
    "stepfun": "STEPFUN_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "openfusion.yaml"


def load_env_file(path: pathlib.Path, env: dict[str, str]) -> dict[str, str]:
    """Load KEY=VALUE lines from a .env file (gitignored secrets). Values here override
    inherited environment, so a stale exported key can't shadow the .env."""
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            env[key] = value
    return env


def inject_vault_keys(env: dict[str, str]) -> dict[str, str]:
    """Pull live keys from omp's vault and add them to env (never written to disk)."""
    for provider, var in PROVIDER_ENV.items():
        if env.get(var):  # respect an already-exported key
            continue
        result = subprocess.run(
            ["omp", "token", provider], capture_output=True, text=True
        )
        token = result.stdout.strip()
        if result.returncode == 0 and token:
            env[var] = token
    return env


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("prompt", help="The conceptual question to fuse across the panel.")
    parser.add_argument("out", nargs="?", help="Output markdown file (default: stdout).")
    parser.add_argument(
        "--max-tokens", type=int, default=1500, help="Cap on the synthesized answer."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help=f"openfusion config path (default: {DEFAULT_CONFIG}).",
    )
    args = parser.parse_args()

    exe = shutil.which("openfusion")
    if not exe:
        sys.exit("error: `openfusion` not found on PATH. Run `pip install -e .` first.")

    env = load_env_file(REPO_ROOT / ".env", os.environ.copy())
    env = inject_vault_keys(env)
    env["OPENFUSION_CONFIG"] = args.config

    cmd = [exe, "ask", args.prompt, "--max-tokens", str(args.max_tokens), "--config", args.config]
    # Panel/judge progress streams live to stderr; the synthesized answer is captured on stdout.
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, env=env)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    answer = proc.stdout.strip()
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    brief = (
        "# Fusion brief\n\n"
        f"_openfusion mixture-of-agents synthesis · {stamp}_\n\n"
        f"**Prompt:** {args.prompt}\n\n"
        "---\n\n"
        f"{answer}\n"
    )

    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(brief, encoding="utf-8")
        print(str(path))
    else:
        sys.stdout.write(brief)


if __name__ == "__main__":
    main()
