"""11-17: the keyless idea run is only on the internal network behind the proxy (tools/dock.sh agent, tools/agent_net.sh, tools/proxy/squid.conf)."""

import os, subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]


def test_agent_container_is_on_the_internal_network_with_the_proxy():
    out = subprocess.run(
        [
            "bash",
            str(R / "tools/dock.sh"),
            "agent",
            "casmi-agent-20261117_1300",
            "true",
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, DOCK_DRY="1"),
    ).stdout
    assert (
        "--network\ncasmi-agent-net" in out
        and "HTTPS_PROXY=http://casmi-agent-proxy:3128" in out
        and "NO_PROXY=" in out
    )
    assert ".kaggle" not in out and ".ssh" not in out and "--gpus" not in out


def test_squid_refuses_lan_host_and_dlbox_ranges():
    c = (R / "tools/proxy/squid.conf").read_text()
    blocked = [l for l in c.splitlines() if l.startswith("acl blocked dst")][0]
    for net in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "100.64.0.0/10",
        "198.51.100.0/24",
    ):
        assert net in blocked, net
    order = [l for l in c.splitlines() if l.startswith("http_access")]
    assert (
        order[0] == "http_access deny !agentnet"
        and order[-1] == "http_access deny all"
    )
    assert order.index("http_access deny blocked") < order.index(
        "http_access allow agentnet"
    )


def test_network_script_requires_internal_and_isolated():
    s = (R / "tools/agent_net.sh").read_text()
    assert (
        "--internal" in s
        and "gateway_mode_ipv4=isolated" in s
        and "@sha256:" in s
    )
