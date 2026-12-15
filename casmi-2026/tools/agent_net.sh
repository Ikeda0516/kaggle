#!/bin/bash
# 11-17 (user: 「お願いします。」, after the question how the idea run's container reaching the LAN is dangerous): the network of the keyless idea
# run. casmi-agent-net is an INTERNAL Docker network (no route out); its only exit is the proxy container casmi-agent-proxy (squid,
# tools/proxy/squid.conf), which is also on the outward bridge casmi-proxy-out and refuses LAN, host and DL-BoxII destinations.
# Idempotent; called by tools/casmi_agent_launch.sh before every start (a failure here = no start: fail closed).
# Image pinned by digest (ubuntu/squid 6.6-24.04_edge, pulled 11-17).
IMG=ubuntu/squid@sha256:8a3baed477e2c282ab8aa5edad442f69873246964f225c5c2ae8364b6610963c
R=/mnt/c/Users/xlq/large/kg/casmi
D() { if id -nG | grep -qw docker; then docker "$@"; else sg docker -c "docker $(printf '%q ' "$@")"; fi; }
D network inspect casmi-agent-net > /dev/null 2>&1 || D network create --internal --subnet 172.30.240.0/24 -o com.docker.network.bridge.gateway_mode_ipv4=isolated casmi-agent-net > /dev/null || exit 1
[ "$(D network inspect casmi-agent-net --format '{{.Internal}}')" = true ] || { echo "casmi-agent-net is not internal" >&2; exit 1; }
# 11-17: and isolated (no host address on the bridge: the host's own services, e.g. its sshd on 0.0.0.0:22, are not reachable either)
D network inspect casmi-agent-net --format '{{index .Options "com.docker.network.bridge.gateway_mode_ipv4"}}' | grep -qx isolated || { echo "casmi-agent-net is not isolated" >&2; exit 1; }
D network inspect casmi-proxy-out > /dev/null 2>&1 || D network create casmi-proxy-out > /dev/null || exit 1
st=$(D inspect -f '{{.State.Running}}' casmi-agent-proxy 2>/dev/null)
if [ "$st" != true ]; then
  [ -n "$st" ] && D rm -f casmi-agent-proxy > /dev/null
  D run -d --restart unless-stopped --name casmi-agent-proxy --network casmi-proxy-out --read-only \
    --tmpfs /var/spool/squid:mode=1777 --tmpfs /var/log/squid:mode=1777,size=64m --tmpfs /run:mode=1777 --tmpfs /tmp:mode=1777 --tmpfs /var/run:mode=1777 \
    --memory 256m --pids-limit 256 --security-opt no-new-privileges --cap-drop ALL --cap-add SETUID --cap-add SETGID \
    -v $R/tools/proxy/squid.conf:/etc/squid/squid.conf:ro --entrypoint /usr/sbin/squid $IMG -N -f /etc/squid/squid.conf > /dev/null || exit 1
fi
D network inspect casmi-agent-net --format '{{range .Containers}}{{.Name}} {{end}}' | grep -qw casmi-agent-proxy || D network connect casmi-agent-net casmi-agent-proxy || exit 1
for i in 1 2 3 4 5 6 7 8 9 10; do [ "$(D inspect -f '{{.State.Running}}' casmi-agent-proxy 2>/dev/null)" = true ] && exit 0; sleep 1; done
echo "casmi-agent-proxy is not running" >&2; exit 1
