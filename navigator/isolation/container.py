"""Run a command in a locked-down container. The ARC container sits on a Docker --internal network (no outbound);
the search proxy is the only container also attached to a normal network. Host environment is never forwarded."""
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

IMAGE = "navigator-arc:latest"
ROOT = Path(__file__).resolve().parent.parent.parent
PROXY = "search-proxy"
READY_PATH = "/healthz"  # proxy readiness: touches no upstream and writes no log line (never /search)
LABEL = "nav-run"  # every container and network we start carries nav-run=<run label> (stale sweep, cleanup)


@dataclass
class ExitInfo:
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


def _docker(*args: str, pass_env: tuple[str, ...] = (), **kw) -> subprocess.CompletedProcess:
    # docker CLI gets PATH/HOME only; secrets reach the container solely through run_in_container's env.
    # pass_env: host env names handed to the CLI so a by-name `-e NAME` can read them (value never in argv).
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""),
           **{k: os.environ[k] for k in pass_env if os.environ.get(k)}}
    return subprocess.run(["docker", *args], capture_output=True, text=True, env=env, **kw)


SECRET_KEY = re.compile(r"API_KEY|TOKEN|SECRET", re.I)


def arc_run_argv(*, name: str, envfile: Path, network: str, workdir: Path, cpus: float, memory: str, pids: int,
                 uid: int, gid: int, cmd: list[str], image: str = IMAGE, label: str | None = None) -> list[str]:
    """Pure builder for the ARC container's `docker run` argv (unit-tested for the exact hardening flags)."""
    if uid == 0:
        raise ValueError("container must not run as root")
    return ["run", "--rm", "--name", name, "--label", f"{LABEL}={label or name}", "--env-file", str(envfile),
            "--network", network,
            "--dns", "127.0.0.1", "--dns-search", ".",  # internal network cannot resolve outside names
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp",
            "--user", f"{uid}:{gid}", "--cpus", str(cpus), "--memory", memory, "--pids-limit", str(pids),
            "-v", f"{Path(workdir).resolve()}:/work", "-w", "/work", image, *cmd]


def arc_env(proxy_url: str, env: dict[str, str]) -> dict[str, str]:
    """The ARC container's whole environment: proxy routing plus the caller's (already key-checked) env.
    Host env is never read, so LLM keys stay with the host shim (D27)."""
    return {"HTTPS_PROXY": proxy_url, "HTTP_PROXY": proxy_url, "NAVIGATOR_SEARCH_URL": proxy_url,
            "HOME": "/work/home", **env}


class ImageUnavailable(RuntimeError):
    """The ARC image id cannot be read (docker missing, image not built): the protocol cannot name the image."""


def arc_image_id(docker=None, *, tries: int = 3, wait_s: float = 5.0, sleep=time.sleep) -> str:
    """The local id (sha256) of the ARC image, so a rebuilt image changes the experiment protocol (final review
    I2). Name lookup is intermittently wrong on Docker Desktop (E-L8): retry inspect, then `docker images -q`.
    Fails closed: no docker or no image raises ImageUnavailable."""
    run, err = docker or _docker, ""
    try:
        for i in range(tries):
            if i:
                sleep(wait_s)
            r = run("image", "inspect", "--format", "{{.Id}}", IMAGE)
            iid = (r.stdout or "").strip()
            if not r.returncode and iid.startswith("sha256:"):
                return iid
            err = (r.stderr or "").strip()[:300]
        r = run("images", "-q", "--no-trunc", IMAGE)
        iid = (r.stdout or "").strip().splitlines()[0] if (r.stdout or "").strip() else ""
        if not r.returncode and iid.startswith("sha256:"):
            return iid
    except OSError as e:
        raise ImageUnavailable(f"docker could not run ({e}): the ARC image id is unknown") from None
    raise ImageUnavailable(f"docker image inspect {IMAGE} failed {tries} times: {err} (build it first: "
                           "docs/runbook.md step 2)")


def build_image() -> None:
    r = _docker("build", "-f", str(ROOT / "docker/arc.Dockerfile"), "-t", IMAGE, str(ROOT))
    if r.returncode:
        raise RuntimeError(f"image build failed: {r.stderr[-2000:]}")


def run_in_container(cmd: list[str], workdir: Path, env: dict[str, str], timeout_s: int, *,
                     T: date | None = None, cpus: float | None = None, memory: str | None = None,
                     cache_dir: Path | None = None, tag: str | None = None, proxy_log_dir: Path | None = None,
                     shim_port: int | None = None, label: str | None = None,
                     search_sources: tuple[str, ...] | None = None) -> ExitInfo:
    """search_sources (dry_run only) narrows the proxy's sources; None = the default pair. tag names the containers (ARC is nav-arc-<tag>, see kill_arc). proxy_log_dir receives the proxy's
    request log (proxy.jsonl), outside the ARC workdir so ARC cannot write it."""
    bad = [k for k in env if SECRET_KEY.search(k)]
    if bad:  # LLM keys stay with the host shim (navigator/llm_shim.py); see decisions.md
        raise ValueError(f"secret env keys not allowed in the ARC container: {bad}")
    if any("\n" in k or "\n" in v for k, v in env.items()):
        raise ValueError("newline in env key or value")
    from navigator.config.loader import load_config
    from navigator.search.sources import parse_sources
    src = [] if search_sources is None else ["-e", f"NAVIGATOR_SEARCH_SOURCES={','.join(parse_sources(','.join(search_sources)))}"]
    if os.environ.get("OPENALEX_API_KEY"):  # proxy only, by NAME: the value never enters argv or the ARC env
        src += ["-e", "OPENALEX_API_KEY"]
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    T, cpus, memory = T or cfg.T, cpus or cfg.container.cpus, memory or cfg.container.memory
    Path(workdir).mkdir(parents=True, exist_ok=True)
    tag = tag or uuid.uuid4().hex[:8]
    internal, outside, proxy = f"nav-int-{tag}", f"nav-out-{tag}", f"{PROXY}-{tag}"
    lab = ["--label", f"{LABEL}={label or tag}"]
    hard = ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cpus", str(cpus), "--memory", memory,
            "--pids-limit", str(cfg.container.pids_limit)]
    try:
        for args in (("network", "create", *lab, "--internal", internal), ("network", "create", *lab, outside)):
            if (r := _docker(*args)).returncode:
                raise RuntimeError(r.stderr)
        # Proxy: agent guard on, only the T it is given; its cache is a separate mount from the ARC workdir.
        cache = Path(cache_dir or workdir.parent / "search_cache")
        cache.mkdir(parents=True, exist_ok=True)
        log = []
        if proxy_log_dir is not None:
            Path(proxy_log_dir).mkdir(parents=True, exist_ok=True)
            log = ["-v", f"{Path(proxy_log_dir).resolve()}:/proxylog", "-e", "NAVIGATOR_PROXY_LOG=/proxylog/proxy.jsonl"]
        # host.docker.internal reaches the host shim (built in on Docker Desktop; host-gateway maps it on Linux)
        r = _docker("run", "-d", "--rm", "--name", proxy, *lab, "--network", outside, *hard,
                    "--add-host", "host.docker.internal:host-gateway",
                    "-e", f"NAVIGATOR_SHIM_URL=http://host.docker.internal:{shim_port or cfg.shim.port}", *log,
                    "-v", f"{cache}:/cache", "-e", f"NAVIGATOR_T={T.isoformat()}", "-e", "NAVIGATOR_AGENT=1",
                    "-e", "NAVIGATOR_CACHE=/cache/search.sqlite", *src, IMAGE, "python", "/app/search_proxy.py",
                    pass_env=("OPENALEX_API_KEY",))
        if r.returncode:
            raise RuntimeError(r.stderr)
        if (r := _docker("network", "connect", "--alias", PROXY, internal, proxy)).returncode:
            raise RuntimeError(r.stderr)
        for _ in range(30):  # wait until the proxy answers so ARC never starts against a dead proxy
            if _docker("exec", proxy, "python", "-c",
                       f"import urllib.request as u;u.urlopen('http://localhost:8080{READY_PATH}',timeout=5)").returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("search proxy did not become ready: " + _docker("logs", proxy).stdout[-1000:])
        url = f"http://{PROXY}:8080"
        envs = arc_env(url, env)
        envfile = Path(workdir).resolve().parent / f".env-{tag}"  # 0600, outside the mounted workdir
        fd = os.open(envfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write("".join(f"{k}={v}\n" for k, v in envs.items()))
        run = arc_run_argv(name=f"nav-arc-{tag}", envfile=envfile, network=internal, workdir=workdir, cpus=cpus,
                           memory=memory, pids=cfg.container.pids_limit, uid=os.getuid(), gid=os.getgid(), cmd=cmd,
                           label=label or tag)
        try:
            p = _docker(*run, timeout=timeout_s)
            return ExitInfo(p.returncode, False, p.stdout, p.stderr)
        except subprocess.TimeoutExpired as e:
            return ExitInfo(124, True, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout")
    finally:
        _docker("rm", "-f", f"nav-arc-{tag}", proxy)
        (Path(workdir).resolve().parent / f".env-{tag}").unlink(missing_ok=True)
        _docker("network", "rm", internal)
        _docker("network", "rm", outside)


def kill_arc(tag: str) -> None:
    """Stop a running ARC container started with run_in_container(tag=tag); run_in_container then cleans up."""
    _docker("rm", "-f", f"nav-arc-{tag}")
