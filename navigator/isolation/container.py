"""Run a command in a locked-down container. The ARC container sits on a Docker --internal network (no outbound);
the search proxy is the only container also attached to a normal network. Host environment is never forwarded."""
import os
import subprocess
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

IMAGE = "navigator-arc:latest"
ROOT = Path(__file__).resolve().parent.parent.parent
PROXY = "search-proxy"


@dataclass
class ExitInfo:
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


def _docker(*args: str, **kw) -> subprocess.CompletedProcess:
    # docker CLI gets PATH/HOME only; secrets reach the container solely through run_in_container's env.
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          env={"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}, **kw)


def build_image() -> None:
    r = _docker("build", "-f", str(ROOT / "docker/arc.Dockerfile"), "-t", IMAGE, str(ROOT))
    if r.returncode:
        raise RuntimeError(f"image build failed: {r.stderr[-2000:]}")


def run_in_container(cmd: list[str], workdir: Path, env: dict[str, str], timeout_s: int, *,
                     T: date | None = None, cpus: float | None = None, memory: str | None = None,
                     cache_dir: Path | None = None) -> ExitInfo:
    from navigator.config.loader import load_config
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    T, cpus, memory = T or cfg.T, cpus or cfg.container.cpus, memory or cfg.container.memory
    tag = uuid.uuid4().hex[:8]
    internal, outside, proxy = f"nav-int-{tag}", f"nav-out-{tag}", f"{PROXY}-{tag}"
    hard = ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp",
            "--user", "65534:65534", "--cpus", str(cpus), "--memory", memory]
    try:
        for args in (("network", "create", "--internal", internal), ("network", "create", outside)):
            if (r := _docker(*args)).returncode:
                raise RuntimeError(r.stderr)
        # Proxy: agent guard on, only the T it is given; its cache is a separate mount from the ARC workdir.
        cache = Path(cache_dir or workdir.parent / "search_cache")
        cache.mkdir(parents=True, exist_ok=True)
        r = _docker("run", "-d", "--rm", "--name", proxy, "--network", outside, *hard,
                    "-v", f"{cache}:/cache", "-e", f"NAVIGATOR_T={T.isoformat()}", "-e", "NAVIGATOR_AGENT=1",
                    "-e", "NAVIGATOR_CACHE=/cache/search.sqlite", IMAGE, "python", "/app/search_proxy.py")
        if r.returncode:
            raise RuntimeError(r.stderr)
        _docker("network", "connect", "--alias", PROXY, internal, proxy)
        url = f"http://{PROXY}:8080"
        envs = {"HTTPS_PROXY": url, "HTTP_PROXY": url, "NAVIGATOR_SEARCH_URL": url, "HOME": "/work/home", **env}
        envfile = Path(workdir).resolve().parent / f".env-{tag}"  # 0600, outside the mounted workdir, so keys stay off argv
        envfile.write_text("".join(f"{k}={v}\n" for k, v in envs.items()))
        envfile.chmod(0o600)
        run = ["run", "--rm", "--name", f"nav-arc-{tag}", "--env-file", str(envfile), "--network", internal, *hard, "-v", f"{Path(workdir).resolve()}:/work", "-w", "/work"]
        try:
            p = _docker(*run, IMAGE, *cmd, timeout=timeout_s)
            return ExitInfo(p.returncode, False, p.stdout, p.stderr)
        except subprocess.TimeoutExpired as e:
            return ExitInfo(124, True, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout")
    finally:
        _docker("rm", "-f", f"nav-arc-{tag}", proxy)
        (Path(workdir).resolve().parent / f".env-{tag}").unlink(missing_ok=True)
        _docker("network", "rm", internal)
        _docker("network", "rm", outside)
