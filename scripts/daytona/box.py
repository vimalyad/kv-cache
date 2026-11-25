"""Small helper to run experiments on a Daytona GPU sandbox.

    uv run python scripts/daytona/box.py up --gpu H100
    uv run python scripts/daytona/box.py sync
    uv run python scripts/daytona/box.py run "uv run python -m kvlab.eval.kl --model Qwen/Qwen2.5-7B"
    uv run python scripts/daytona/box.py logs
    uv run python scripts/daytona/box.py pull
    uv run python scripts/daytona/box.py down

GPU boxes are ephemeral: once stopped they are gone, so always `pull` before
`down` or before the TTL runs out.

Reads DAYTONA_API_KEY (and optionally HF_TOKEN) from .env. The id of the
current box is kept in .daytona_box so later commands find it.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".daytona_box"
REMOTE = "/home/daytona/kv-cache"


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.strip().partition("=")
            if k and not k.startswith("#"):
                os.environ.setdefault(k, v)


def client():
    from daytona import Daytona

    return Daytona().v0


def box():
    if not STATE.exists():
        sys.exit("no box, run `up` first")
    return client().get(STATE.read_text().strip())


def sh(sb, cmd, timeout=600, cwd=None):
    r = sb.process.exec(cmd, cwd=cwd, timeout=timeout)
    out = (r.result or "").rstrip()
    if out:
        print(out)
    if r.exit_code:
        sys.exit(f"remote command failed ({r.exit_code}): {cmd}")
    return out


def cmd_up(a):
    from daytona.v0 import CreateSandboxFromImageParams, GpuType, Resources

    params = CreateSandboxFromImageParams(
        name=a.name,
        image=a.image,
        resources=Resources(cpu=a.cpu, memory=a.memory, disk=a.disk, gpu=a.gpus, gpu_type=GpuType[a.gpu]),
        labels={"project": "kv-cache"},
        # GPU boxes have to be ephemeral (deleted when stopped). Idle auto stop
        # would kill long runs, so it is off and a hard TTL is the safety net.
        auto_stop_interval=0,
        auto_delete_interval=0,
        ttl_minutes=a.ttl,
    )
    t = time.time()
    sb = client().create(params, timeout=1800)
    STATE.write_text(sb.id)
    print(f"box {sb.id} up in {time.time() - t:.0f}s")
    sh(sb, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")


def cmd_sync(a):
    sb = box()
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, text=True).split()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            if f.startswith("results/") or not (ROOT / f).is_file():
                continue
            tar.add(ROOT / f, arcname=f)
    sb.fs.upload_file(buf.getvalue(), "/tmp/code.tgz")
    sh(sb, f"mkdir -p {REMOTE} && tar xzf /tmp/code.tgz -C {REMOTE}")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    sb.fs.upload_file(f"{commit}{'-dirty' if dirty else ''}\n".encode(), f"{REMOTE}/COMMIT")
    hf = os.environ.get("HF_TOKEN", "")
    if hf:
        sb.fs.upload_file(f"HF_TOKEN={hf}\n".encode(), f"{REMOTE}/.env")
    # the CUDA runtime image is bare: no curl, no python
    sh(
        sb,
        "command -v curl >/dev/null || (apt-get update -qq && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates git >/dev/null)",
        timeout=900,
    )
    sh(sb, "test -x ~/.local/bin/uv || (curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null)", timeout=300)
    sh(sb, "~/.local/bin/uv sync -q", timeout=1800, cwd=REMOTE)
    print(f"synced {len(files)} files")


def cmd_run(a):
    sb = box()
    log = f"logs/{time.strftime('%Y%m%d-%H%M%S')}.log"
    full = (
        f"cd {REMOTE} && mkdir -p logs && "
        f"(set -a; [ -f .env ] && . ./.env; set +a; export PATH=$HOME/.local/bin:$PATH; "
        f"nohup bash -c {sh_quote(a.command)} > {log} 2>&1 &) && echo started"
    )
    sh(sb, full)
    (ROOT / ".daytona_lastlog").write_text(log)
    print(f"log: {log}")


def sh_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def cmd_logs(a):
    sb = box()
    log = a.log or (ROOT / ".daytona_lastlog").read_text().strip()
    sh(sb, f"tail -n {a.n} {REMOTE}/{log}")


def cmd_exec(a):
    sh(box(), a.command, timeout=a.timeout, cwd=REMOTE)


def cmd_pull(a):
    sb = box()
    sh(sb, f"cd {REMOTE} && tar czf /tmp/results.tgz results logs 2>/dev/null || true")
    data = sb.fs.download_file("/tmp/results.tgz")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(ROOT, filter="data")
    print("pulled results/ and logs/")


def cmd_await(a):
    """Wait until the run log contains the marker, then pull right away.

    GPU boxes are deleted when their TTL runs out, so results that are not
    pulled as soon as a job ends can be lost (this happened once)."""
    log = a.log or (ROOT / ".daytona_lastlog").read_text().strip()
    t0 = time.time()
    while True:
        try:
            r = box().process.exec(f"grep -c -- {sh_quote(a.marker)} {REMOTE}/{log} || true", timeout=60)
            hit = (r.result or "0").strip() not in ("", "0")
        except Exception as e:  # the API sometimes answers with a 5xx page, keep waiting
            print(f"poll failed ({type(e).__name__}), retrying")
            hit = False
        if hit:
            break
        if time.time() - t0 > a.max_minutes * 60:
            print("gave up waiting, pulling what is there")
            break
        time.sleep(30)
    cmd_pull(a)
    print(f"done after {(time.time() - t0) / 60:.1f} min")


def cmd_down(a):
    sb = box()
    client().delete(sb)
    STATE.unlink()
    print("box deleted")


def main():
    load_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("--name", default=f"kvlab-{int(time.time())}")
    up.add_argument("--gpu", default="H100")
    up.add_argument("--gpus", type=int, default=1)
    up.add_argument("--cpu", type=int, default=16)
    up.add_argument("--memory", type=int, default=128)
    up.add_argument("--disk", type=int, default=200)
    up.add_argument("--image", default="nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04")
    up.add_argument("--ttl", type=int, default=480, help="hard lifetime in minutes")
    sub.add_parser("sync")
    r = sub.add_parser("run")
    r.add_argument("command")
    lg = sub.add_parser("logs")
    lg.add_argument("--log")
    lg.add_argument("-n", type=int, default=40)
    ex = sub.add_parser("exec")
    ex.add_argument("command")
    ex.add_argument("--timeout", type=int, default=600)
    sub.add_parser("pull")
    aw = sub.add_parser("await")
    aw.add_argument("--log")
    aw.add_argument("--marker", default="=== done")
    aw.add_argument("--max-minutes", type=int, default=240)
    sub.add_parser("down")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
