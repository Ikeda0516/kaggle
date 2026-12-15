#!/bin/bash
# Real-box checks of tools/dbox.sh on DL-BoxII (11-16; the pytest side only sees command lines). Uses a scratch base under /tmp, removed at
# the end; no GPU. Run on the server: bash dbox_check.sh [TOOLS_DIR]   (prints ok / FAIL lines; exit 1 on any FAIL)
T=${1:-$HOME/casmi/tools}; S=$(mktemp -d /tmp/dboxchk.XXXXXX); export DBOX_BASE=$S DBOX_MIN_FREE_GB=1
mkdir -p $S/zip/z1 $S/in $S/run/r1/work $S/env/bin
/usr/bin/python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1],'w'); z.writestr('d/x.txt','hello'); z.writestr('../evil','e'); z.close()" $S/zip/z1/a.zip
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
run() { bash $T/dbox.sh run r1 -- "$@" 2>&1; }
bash $T/dbox.sh unzip z1 > $S/unzip.log 2>&1; rc=$?
[ $rc = 0 ] && [ "$(cat $S/in/z1/d/x.txt 2>/dev/null)" = hello ] && [ ! -e $S/in/evil ] && [ ! -e $S/evil ] && ok "unzip (report: $(head -1 $S/in/z1/_cbox_unzip.txt))" || bad "unzip rc=$rc: $(tail -3 $S/unzip.log)"
out=$(run sh -c 'echo hi > /kaggle/working/w && echo hi > /tmp/t && echo hi > /dev/shm/s && cat /kaggle/working/w'); [ "$out" = hi ] && [ -f $S/run/r1/work/w ] && ok "work, tmp and /dev/shm are writable" || bad "write: $out"
out=$(run sh -c 'for p in /x /run/x /var/x /dev/x /etc/x /usr/x /proc/x /kaggle/x; do touch $p 2>/dev/null && echo W:$p; done; echo done'); [ "$out" = done ] && ok "nothing else is writable" || bad "writable: $out"
out=$(run sh -c "ls -d $HOME/.ssh $HOME/casmi $HOME/ntl $HOME/kg $HOME/.cache /data1 /data2 /var/tmp/casmi_base /root 2>/dev/null; ls $HOME | wc -l"); [ "$out" = 1 ] || [ "$out" = 0 ] && ok "no home, no keys, no repositories ($out entry under the home: .local)" || bad "visible: $out"
out=$(run sh -c 'timeout 3 bash -c "echo > /dev/tcp/1.1.1.1/53" 2>&1 | tail -1; ls /sys/class/net | tr "\n" " "; cat /proc/net/dev | grep -c ":"'); echo "$out" | grep -q "unreachable\|refused\|denied\|No route" && ok "no network ($(echo $out | cut -c1-80))" || bad "network: $out"
out=$(run sh -c 'unshare -Ur true 2>&1; unshare -n true 2>&1; grep -E "^(Seccomp|NoNewPrivs|CapEff):" /proc/self/status | tr -s "\t\n" " "'); echo "$out" | grep -q "Seccomp: 2" && [ "$(echo "$out" | grep -c "Operation not permitted")" -ge 2 ] && ok "seccomp on, nested namespaces refused" || bad "seccomp: $out"
exec 6< /etc/hostname
out=$(run sh -c 'ls /proc/self/fd | tr "\n" " "; readlink /proc/self/fd/0'); exec 6<&-
echo "$out" | grep -q "^0 1 2 3 /dev/null$" && ok "no inherited file descriptor, stdin /dev/null" || bad "fds: $out"
out=$(run sh -c 'env | cut -d= -f1 | sort | tr "\n" " "; cat /proc/self/oom_score_adj; ulimit -c; keyctl show @s 2>/dev/null | wc -l'); echo "$out" | grep -q "1000" && ! echo "$out" | grep -qE "SSH_|KAGGLE|_TOKEN|DISPLAY" && ok "clean environment, oom_score_adj 1000 ($(echo $out | tr "\n" " " | cut -c1-200))" || bad "env: $out"
run sh -c 'exit 7' > /dev/null; rc=$?; [ $rc = 7 ] && ok "exit code passes (7)" || bad "exit code $rc"
( bash $T/dbox.sh run r1 -- sleep 4 > /dev/null 2>&1 & ); sleep 1; out=$(run true); echo "$out" | grep -q "already running" && ok "one run per name" || bad "lock: $out"; sleep 4
out=$(DBOX_MAX_LOG_MB=1 bash $T/dbox.sh run r1 -- sh -c 'yes 0123456789 | head -c 50000000' 2>&1 | wc -c); [ "$out" -le 1100000 ] && ok "output capped ($out bytes)" || bad "log cap: $out bytes"
t0=$(date +%s); bash $T/dbox.sh run r1 -- true | cat > /dev/null; t1=$(date +%s); [ $((t1 - t0)) -le 8 ] && ok "returns at once through a pipe ($((t1 - t0)) s)" || bad "pipe held for $((t1 - t0)) s"
out=$(DBOX_MIN_FREE_GB=100000 bash $T/dbox.sh run r1 -- true 2>&1); echo "$out" | grep -q "free" && ok "refuses to start below the free-space floor" || bad "floor: $out"
out=$(run sh -c 'nvidia-smi > /dev/null 2>&1 && echo GPU; echo end'); [ "$out" = end ] && ok "no GPU without --gpu" || bad "gpu: $out"
rm -rf --one-file-system "${S:?}"; pgrep -u $(id -u) -f "dboxchk" > /dev/null && bad "leftover processes" || ok "no leftover process"
exit $fail
