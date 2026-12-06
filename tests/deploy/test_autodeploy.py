"""The self-hosted deployer's decisions (deploy/self-hosted/deployer/
autodeploy.py), driven by a fake git, GitHub API and iptables: what it
deploys, when, and what it never deploys."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "deploy" / "self-hosted"
_spec = importlib.util.spec_from_file_location("autodeploy", HOST / "deployer" / "autodeploy.py")
autodeploy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(autodeploy)

A, B = "a" * 40, "b" * 40


class World:
    """main's head, each commit's gate, whether deploy.sh succeeds, and the
    VM's iptables; records what was run."""

    def __init__(self):
        self.head, self.gates, self.deploy_ok = A, {}, True
        self.chains: dict[str, list[str]] = {"DOCKER-USER": []}
        self.deployed: list[str] = []
        self.checked_out = None
        self.iptables: list[list[str]] = []
        self.now, self.api_calls = 0.0, 0
        self.git_env: list[dict] = []
        self.deploy_env: list[dict] = []
        self.bridge: str | None = "172.17.0.1"      # the VM's docker0 address

    def run(self, cmd, **kw):
        ok = subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "git" and {"ls-remote", "clone", "fetch"} & set(cmd):
            self.git_env.append(kw.get("env") or {})
        if cmd[:2] == ["git", "ls-remote"]:
            ok.stdout = f"{self.head}\trefs/heads/main\n"
        elif cmd[0] == "git" and "checkout" in cmd:
            self.checked_out = cmd[-1]
        elif cmd[0] == "bash":
            self.deployed.append(self.checked_out)
            self.deploy_env.append(kw.get("env") or {})
            ok.returncode = 0 if self.deploy_ok else 1
        elif cmd[0] == "iptables":
            return self._iptables(cmd[1:], ok)
        elif cmd[0] == "iptables-legacy":
            ok.returncode = 1
        return ok

    def _iptables(self, args, ok):
        self.iptables.append(args)
        op, chain = args[0], args[1]
        if op == "-S":
            if chain not in self.chains:
                ok.returncode = 1
            else:
                ok.stdout = "".join(f"{line}\n" for line in [f"-N {chain}", *self.chains[chain]])
        elif op in ("-N", "-F"):
            self.chains[chain] = []
        elif op == "-A":
            self.chains[chain].append(" ".join(args))
        elif op == "-C":
            ok.returncode = 0 if f"-A {chain} {' '.join(args[2:])}" in self.chains[chain] else 1
        elif op == "-I":
            self.chains[chain].insert(0, f"-A {chain} {' '.join(args[3:])}")
        return ok

    def api(self, url, token, proxy=None):
        self.api_calls += 1
        self.api_proxy = proxy
        sha = url.split("/commits/")[1].split("/")[0]
        gate = self.gates.get(sha)
        if gate is None:
            return {"check_runs": []}
        status, conclusion = gate
        return {"check_runs": [{"status": status, "conclusion": conclusion}]}


@pytest.fixture
def world():
    return World()


@pytest.fixture
def deployer(world, tmp_path, monkeypatch):
    secrets = tmp_path / "prod.env"
    secrets.write_text("HA_PUBLIC_URL='https://example.test'\n")
    (tmp_path / "work").mkdir()
    env = {"HA_REPO_URL": "https://github.com/o/r.git", "HA_GATE_CHECK": "release-gate",
           "HA_ENV_FILE": str(secrets), "HA_WORK": str(tmp_path / "work"),
           "HA_EGRESS_PORT": "3128"}
    monkeypatch.setattr(autodeploy, "interface_ipv4",
                        lambda name: world.bridge if name == autodeploy.BRIDGE else None)
    return autodeploy.Deployer(env, run=world.run, api=world.api, clock=lambda: world.now)


def test_deploys_only_a_head_whose_gate_passed_and_only_once(world, deployer):
    assert deployer.step() == "gate-pending"                 # no check run yet
    world.gates[A] = ("in_progress", None)
    world.now += 200
    assert deployer.step() == "gate-pending"
    assert world.deployed == []
    world.gates[A] = ("completed", "success")
    world.now += 200
    assert deployer.step() == "deployed"
    assert world.deployed == [A]
    assert deployer.step() == "current"
    assert world.deployed == [A]


def test_a_failed_gate_is_never_deployed(world, deployer):
    world.gates[A] = ("completed", "failure")
    assert deployer.step() == "gate-failed"
    assert deployer.step(again=True) == "gate-failed"
    assert world.deployed == []


def test_a_failed_deploy_waits_for_an_operator_or_the_next_head(world, deployer):
    world.gates[A] = ("completed", "success")
    world.deploy_ok = False
    assert deployer.step() == "deploy-failed"
    assert deployer.step() == "failed-before"
    assert world.deployed == [A]
    world.deploy_ok = True
    assert deployer.step(again=True) == "deployed"            # `autodeploy deploy`
    world.head, world.gates[B] = B, ("completed", "success")
    assert deployer.step() == "deployed"
    assert world.deployed == [A, A, B]


def test_manual_deploy_rolls_the_current_head_again(world, deployer):
    world.gates[A] = ("completed", "success")
    deployer.step()
    assert deployer.step(again=True) == "deployed"
    assert world.deployed == [A, A]


def test_egress_rules_are_in_place_before_a_deploy_and_untouched_by_idle_passes(world, deployer):
    assert deployer.step() == "gate-pending"
    assert world.iptables == []                                 # an idle pass reads no rules
    world.gates[A] = ("completed", "success")
    world.now += 200
    deployer.step()
    chain = world.chains["HA-EGRESS"]
    for net in autodeploy.Egress.PRIVATE:
        assert f"-A HA-EGRESS -d {net} -j DROP" in chain
    assert world.chains["DOCKER-USER"] == ["-A DOCKER-USER -j HA-EGRESS"]
    world.iptables.clear()
    deployer.step()                                             # current: nothing to do
    assert world.iptables == []


def test_ensure_repairs_lost_rules_and_leaves_intact_ones_alone(world, deployer):
    deployer.egress.ensure()
    chain = list(world.chains["HA-EGRESS"])
    world.iptables.clear()
    deployer.egress.ensure()
    assert not [a for a in world.iptables if a[0] in ("-F", "-N", "-A", "-I")], world.iptables
    world.chains["HA-EGRESS"] = chain[:2]                       # a VM restart lost some
    deployer.egress.ensure()
    assert world.chains["HA-EGRESS"] == chain


def test_the_gate_the_deployer_waits_for_is_a_job_of_the_release_workflow():
    """The deployer reads the check run by name; a renamed job would leave it
    waiting forever on a gate that never reports."""
    compose = yaml.safe_load((HOST / "deployer.compose.yml").read_text())
    gate = compose["services"]["deployer"]["environment"]["HA_GATE_CHECK"]
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())
    assert gate in workflow["jobs"], (gate, list(workflow["jobs"]))
    assert "main" in workflow[True]["push"]["branches"]


def test_a_pending_gate_is_asked_about_at_most_once_per_poll_interval(world, deployer):
    """30 s passes against a pending gate must not spend the anonymous API
    quota (60 an hour)."""
    for _ in range(4):                                          # two minutes of passes
        assert deployer.step() == "gate-pending"
        world.now += 30
    assert world.api_calls == 1
    world.gates[A] = ("completed", "success")
    world.now += 1
    assert deployer.step() == "deployed"
    assert world.api_calls == 2


def test_the_hosts_proxy_is_not_a_destination_containers_may_reach(world, deployer, tmp_path):
    """Containers go out through the route, which runs on the VM's own
    network; the host's proxy stays behind the private-range drops."""
    (tmp_path / "prod.env").write_text("HTTPS_PROXY=http://192.168.5.2:7897\n")
    deployer.ensure_egress()
    assert not [r for r in world.chains["HA-EGRESS"] if "--dport" in r]
    assert "-A HA-EGRESS -d 192.168.0.0/16 -j DROP" in world.chains["HA-EGRESS"]


def _route_vars(environment: dict) -> dict:
    return {k: v for k, v in environment.items() if k.lower().endswith("_proxy")}


def test_the_build_and_the_app_go_out_through_the_route():
    """docker-compose.yml points the app's build and the app at the route, at
    the address AND port the deployer passes in. (The tunnel's edge
    connection takes no HTTP proxy.)"""
    base = yaml.safe_load((HOST / "docker-compose.yml").read_text())
    port = yaml.safe_load((HOST / "deployer.compose.yml").read_text())[
        "x-host"]["HA_EGRESS_PORT"]
    route = "http://${HA_EGRESS_HOST"
    users = {"build": base["services"]["app"]["build"], "app": base["services"]["app"]}
    for name, user in users.items():
        env = user["args"] if name == "build" else user["environment"]
        proxies = _route_vars(env)
        assert set(proxies) == {"HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                                "NO_PROXY", "no_proxy"}, name
        for key, value in proxies.items():
            assert value.startswith("${HA_NO_PROXY" if "no_" in key.lower() else route), \
                (name, key, value)
            assert "${HA_EGRESS_PORT" in value or "no_" in key.lower(), (name, key, value)
    assert port.isdigit()


def test_no_part_of_the_deployment_assumes_what_a_hosts_names_mean():
    """`host.docker.internal` is the engine's name, not this host's address:
    on a Linux host the engine points it at the bridge gateway, and under a
    Linux VM on another OS (colima, Docker Desktop) at the machine outside
    the VM, where no route runs — the app then has no way out at all, and
    its build fails fetching dependencies. The deployment names no host:
    the deployer reads the address and passes it (`route_host`)."""
    files = [path for path in HOST.rglob("*")
             if path.is_file() and path.suffix in (".yml", ".yaml", ".sh")]
    assert [p.name for p in files if p.name == "docker-compose.yml"]    # the scan sees it
    offenders = {path.name for path in files
                 for line in path.read_text().splitlines()
                 if not line.lstrip().startswith("#") and "docker.internal" in line}
    assert offenders == set(), offenders


def test_the_deployer_passes_the_route_address_it_reads_off_the_bridge(world, deployer):
    """The address and the port travel together, from the one place that
    knows both: the host the route listens on."""
    world.gates[A] = ("completed", "success")
    assert deployer.step() == "deployed"
    [env] = world.deploy_env
    assert env["HA_EGRESS_HOST"] == "172.17.0.1"
    assert env["HA_EGRESS_PORT"] == "3128"


def test_without_a_bridge_address_nothing_is_rolled_and_the_commit_is_not_blamed(world,
                                                                                 deployer):
    """A build and an app pointed at a route they cannot reach serve nothing,
    so nothing is rolled — but this host is what is wrong, not the commit: a
    commit recorded failed is never retried on its own, and a bridge that
    comes back would leave a good head undeployed until an operator noticed."""
    world.bridge = None
    world.gates[A] = ("completed", "success")
    assert deployer.step() == "no-route"
    assert world.deployed == []
    assert deployer.state() == {}                               # not blamed
    world.bridge = "172.17.0.1"
    assert deployer.step() == "deployed"


def test_the_route_outlives_the_app_stack_and_shares_the_deployers_port():
    compose = yaml.safe_load((HOST / "deployer.compose.yml").read_text())
    egress, deployer = compose["services"]["egress"], compose["services"]["deployer"]
    assert egress["command"] == ["egress"]
    assert egress["network_mode"] == deployer["network_mode"] == "host"
    assert egress["environment"]["HA_EGRESS_PORT"] == deployer["environment"]["HA_EGRESS_PORT"]
    assert egress["restart"] == "unless-stopped"
    assert "egress" in deployer["depends_on"]


def test_deploy_sh_completes_no_proxy_with_loopback_and_the_compose_services(tmp_path):
    """The real deploy.sh, up to its first build, against a docker stub that
    answers `config --services` and records the rest."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "docker").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"config --services"*) printf "app\\ntunnel\\n"; exit 0;;\n'
        '  *"ps -q app"*) exit 0;;\n'          # nothing running: the first deploy
        "esac\n"
        'echo "$HA_NO_PROXY|$*" >> "$RECORD"; exit 1\n')
    (stub / "docker").chmod(0o755)
    secrets = tmp_path / "prod.env"
    secrets.write_text("HTTP_PROXY=http://192.168.5.2:7897\nNO_PROXY=beszel\n")
    record = tmp_path / "record"
    subprocess.run(["bash", str(HOST / "deploy.sh")], cwd=ROOT, env={
        "PATH": f"{stub}:/usr/bin:/bin", "HA_ENV_FILE": str(secrets), "NO_PULL": "1",
        "RECORD": str(record)}, capture_output=True, check=False)   # the stub fails the build
    recorded = [line.split("|") for line in record.read_text().splitlines()]
    no_proxy, _args = recorded[0]
    assert no_proxy.split(",") == ["localhost", "127.0.0.1", "::1", "app", "tunnel", "beszel"]
    assert any("build app" in line for _no_proxy, line in recorded), recorded


def test_the_deployer_reaches_github_through_the_route(world, deployer, tmp_path):
    """git and the gate query take the route whatever the secrets name: the
    route, not the deployer, decides between the host's proxy and direct."""
    (tmp_path / "prod.env").write_text("HTTPS_PROXY=http://192.168.5.2:7897\nNO_PROXY=beszel\n")
    world.gates[A] = ("completed", "success")
    assert deployer.step() == "deployed"
    assert world.api_proxy == "http://127.0.0.1:3128"
    assert len(world.git_env) == 3                              # ls-remote, clone, fetch
    for env in world.git_env:
        assert env.get("HTTPS_PROXY") == "http://127.0.0.1:3128"
        assert env.get("NO_PROXY") == "localhost,127.0.0.1,::1"


def test_the_deployer_runs_under_an_init_that_reaps_orphans():
    """A git killed on its timeout orphans its git-remote-https; python as
    PID 1 never reaps it, so the container needs Docker's init."""
    compose = yaml.safe_load((HOST / "deployer.compose.yml").read_text())
    assert compose["services"]["deployer"].get("init") is True


def _deploy_sh_host(tmp_path, *, smoke_fails: bool = False, running: bool = True,
                    layers: int = 0, engine_fails: bool = False, allow_cold: bool = False,
                    first_roll_fails: bool = False, prune_fails: bool = False):
    """deploy.sh end to end against stubs: a docker that answers
    `config --services`, `ps -q`, `inspect` and the two `compose run` steps
    (`layers` is what the artifact check exits with, `engine_fails` the
    engine read, `first_roll_fails` the first `up -d`, `prune_fails` the
    image prune), and a smoke that
    passes or fails. Returns the process and the recorded docker command
    lines."""
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "docker").write_text(
        "#!/bin/sh\n"
        'echo "$*" >> "$RECORD"\n'
        'case "$*" in\n'
        '  *"config --services"*) printf "app\\ntunnel\\n"; exit 0;;\n'
        + ('  *"ps -q app"*) printf "old-container"; exit 0;;\n' if running else
           '  *"ps -q app"*) exit 0;;\n')
        + '  *"image inspect"*) printf "sha256:newimage"; exit 0;;\n'
        '  *inspect*) printf "sha256:oldimage"; exit 0;;\n'
        f'  *release_layers*) exit {layers};;\n'
        f'  *engine_version*) printf "engine0"; exit {1 if engine_fails else 0};;\n'
        + ('  *"up -d"*) [ -f "$RECORD.rolled" ] && exit 0; '
           ': > "$RECORD.rolled"; exit 1;;\n' if first_roll_fails else "")
        + ('  *"image prune"*) exit 1;;\n' if prune_fails else "")
        + "esac\n"
        "exit 0\n")
    (stub / "docker").chmod(0o755)
    (stub / "python3").write_text(
        "#!/bin/sh\n"
        'case "$*" in *post_deploy_smoke*) echo "smoke $*" >> "$RECORD"; '
        f'exit {1 if smoke_fails else 0};; esac\n'
        'exec /usr/bin/python3 "$@"\n')
    (stub / "python3").chmod(0o755)
    secrets = tmp_path / "prod.env"
    secrets.write_text("HA_PUBLIC_URL=https://example.test\n")
    record = tmp_path / "record"
    record.write_text("")
    environment = {
        "PATH": f"{stub}:/usr/bin:/bin", "HA_ENV_FILE": str(secrets), "NO_PULL": "1",
        "HA_EGRESS_HOST": "172.17.0.1", "HA_EGRESS_PORT": "3128",
        "HA_PUBLIC_URL": "https://example.test", "RECORD": str(record)}
    if allow_cold:
        environment["HA_ALLOW_COLD"] = "1"
    done = subprocess.run(["bash", str(HOST / "deploy.sh")], cwd=ROOT,
                          env=environment, capture_output=True, text=True, check=False)
    return done, record.read_text().splitlines()


def _rolled(lines: list) -> bool:
    return any(line.endswith("up -d") for line in lines)


def test_a_release_whose_artifacts_are_not_published_is_not_rolled(tmp_path):
    """The gate of the 2b1dbe7f deploy: a release that pulls no artifact
    boots cold and computes every view on request, so nothing is rolled and
    what serves keeps serving."""
    done, lines = _deploy_sh_host(tmp_path, layers=2)
    assert done.returncode == 1
    assert not _rolled(lines), lines
    assert "not rolling" in done.stderr
    assert "smoke" not in "\n".join(lines)


def test_allowing_a_cold_roll_does_not_waive_unreadable_indexes(tmp_path):
    """2 is "this layer has none", which an operator may waive; 1 is "the
    indexes could not be read" — no credentials, or no way out of the
    container through the route — which says nothing about the release."""
    done, lines = _deploy_sh_host(tmp_path, layers=2, allow_cold=True)
    assert done.returncode == 0 and _rolled(lines)
    done, lines = _deploy_sh_host(tmp_path, layers=1, allow_cold=True)
    assert done.returncode == 1 and not _rolled(lines)


def test_a_partial_roll_puts_the_image_back_as_a_failed_smoke_does(tmp_path):
    """Everything that fails once the stack is rolled puts the previous
    image back, not only a failed smoke — `up -d` can recreate the app and
    then fail on another service, which used to exit straight past the
    roll-back and leave an unsmoked release serving."""
    done, lines = _deploy_sh_host(tmp_path, first_roll_fails=True)
    assert done.returncode == 1
    assert "tag sha256:oldimage huggingarch:local" in lines, lines
    assert "putting sha256:oldimage back" in done.stderr
    # The release's own smoke never ran (the roll did not finish); the one
    # recorded is the roll-back's own check that what serves now answers.
    assert [line for line in lines if line.startswith("smoke ")] == [
        "smoke tools/post_deploy_smoke.py http://127.0.0.1:8000 --gallery-wait 120"], lines


def test_nothing_unsmoked_is_rolled(tmp_path):
    """What can fail is asked before the roll, not after: the artifact check
    and the engine read run against a container of the new image while the
    previous release still serves."""
    done, lines = _deploy_sh_host(tmp_path, engine_fails=True)
    assert done.returncode == 1
    assert not _rolled(lines), lines                # nothing was rolled at all
    steps = [i for i, line in enumerate(lines)
             if "release_layers" in line or "engine_version" in line
             or line.endswith("up -d")]
    done, lines = _deploy_sh_host(tmp_path)
    order = [("layers" if "release_layers" in line else
              "engine" if "engine_version" in line else "roll")
             for line in lines
             if "release_layers" in line or "engine_version" in line
             or line.endswith("up -d")]
    assert order == ["layers", "engine", "roll"], (order, steps)


def test_housekeeping_after_the_smoke_is_not_a_failed_deploy(tmp_path):
    """The image prune runs after the release is accepted; a failure there
    used to be reported as DEPLOY FAILED while the new release served — and
    must not put a release that passed its smoke back."""
    done, lines = _deploy_sh_host(tmp_path, prune_fails=True)
    assert done.returncode == 0
    assert [line for line in lines if line.startswith("tag ")] == []
    assert "prune failed" in done.stderr


def test_a_host_that_cannot_say_what_serves_does_not_roll(tmp_path):
    """Reading the serving image is what makes the roll undoable. "Nothing
    is running" and "cannot tell" must not be the same state, or a failed
    smoke leaves the failed release serving."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "docker").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"config --services"*) printf "app\\ntunnel\\n"; exit 0;;\n'
        '  *"ps -q app"*) echo "cannot connect to the daemon" >&2; exit 1;;\n'
        "esac\n"
        'echo "$*" >> "$RECORD"; exit 0\n')
    (stub / "docker").chmod(0o755)
    record = tmp_path / "record"
    record.write_text("")
    secrets = tmp_path / "prod.env"
    secrets.write_text("")
    done = subprocess.run(["bash", str(HOST / "deploy.sh")], cwd=ROOT, env={
        "PATH": f"{stub}:/usr/bin:/bin", "HA_ENV_FILE": str(secrets), "NO_PULL": "1",
        "HA_EGRESS_HOST": "172.17.0.1", "HA_EGRESS_PORT": "3128",
        "RECORD": str(record)}, capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert "cannot say what serves" in done.stderr
    assert not _rolled(record.read_text().splitlines())


def test_a_release_that_fails_its_smoke_does_not_keep_serving(tmp_path):
    """deploy.sh rolls first and smokes after, so a failed smoke must put
    the image that was serving back: three deploys were recorded DEPLOY
    FAILED while the release that failed its smoke served (2026-12-06)."""
    done, lines = _deploy_sh_host(tmp_path, smoke_fails=True)
    assert done.returncode == 1
    tag = [line for line in lines if line.startswith("tag ")]
    assert tag == ["tag sha256:oldimage huggingarch:local"], lines
    # Put back after the smoke it failed, and the stack rolled again onto it.
    smoked = [i for i, line in enumerate(lines) if line.startswith("smoke ")]
    tagged = lines.index("tag sha256:oldimage huggingarch:local")
    assert tagged > min(smoked), lines
    assert "rolled back to sha256:oldimage" in done.stderr
    # And the release put back is smoked too: the roll-back restores the
    # image, not the state the failed release may have written.
    assert max(smoked) > tagged, lines
    assert "DOES NOT PASS ITS SMOKE" in done.stderr
    assert "prune" not in "\n".join(lines)          # the bad image is not what to keep


def test_a_passing_smoke_keeps_the_new_release(tmp_path):
    done, lines = _deploy_sh_host(tmp_path)
    assert done.returncode == 0
    assert [line for line in lines if line.startswith("tag ")] == []
    assert len([line for line in lines if line.startswith("smoke ")]) == 2   # loopback, public


def test_a_first_deploy_has_nothing_to_put_back_and_says_so(tmp_path):
    done, lines = _deploy_sh_host(tmp_path, smoke_fails=True, running=False)
    assert done.returncode == 1
    assert [line for line in lines if line.startswith("tag ")] == []
    assert "no earlier image was running" in done.stderr
    assert "IS SERVING" in done.stderr
