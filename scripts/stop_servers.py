"""Stop llama-server processes started by this repo (ports 8100-8131). Leaves any other llama-server alone."""
import os
import re
import signal
import subprocess

out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
n = 0
for line in out.splitlines():
    pid, _, cmd = line.strip().partition(" ")
    m = re.search(r"--port (\d+)", cmd)
    if "llama-server" in cmd and m and 8100 <= int(m.group(1)) <= 8131:
        os.kill(int(pid), signal.SIGKILL)
        print(f"killed pid {pid} (port {m.group(1)})")
        n += 1
print(f"{n} server(s) stopped")
