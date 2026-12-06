#!/bin/bash
# Runs at every boot. Powers the VM off after 30 idle minutes (no GPU work, no logged-in user, no /tmp/keepalive).
cat > /usr/local/bin/idle-off.sh <<'S'
#!/bin/bash
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
busy=0
[ "${util:-0}" -gt 3 ] && busy=1
[ -n "$(who)" ] && busy=1
pgrep -f 'run_stage|scripts/' >/dev/null && busy=1
[ -e /tmp/keepalive ] && busy=1
f=/run/idle-minutes
if [ $busy = 1 ]; then echo 0 > $f; else n=$(( $(cat $f 2>/dev/null || echo 0) + 1 )); echo $n > $f; [ $n -ge 30 ] && poweroff; fi
S
chmod +x /usr/local/bin/idle-off.sh
echo '* * * * * root /usr/local/bin/idle-off.sh' > /etc/cron.d/idle-off
