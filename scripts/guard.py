"""Memory watchdog: run a heavy job and protect the Mac from running out of memory.

  python scripts/guard.py --log logs/guard_teacher.log -- python scripts/gen_pairs.py

Every 2 s it reads macOS memory pressure (kern.memorystatus_vm_pressure_level),
the free-memory percentage (kern.memorystatus_level) and swap usage.
  * tight  (free < --pause-free %, pressure "warn", or swap above --max-swap-gb): PAUSE the job (SIGSTOP)
  * recovered (free > pause+8 % and pressure normal): RESUME it (SIGCONT)
  * critical pressure, or still tight after --kill-after s while paused: STOP it (SIGTERM, then SIGKILL)
It also refuses to start a job if another known heavy job is already running.
All jobs it runs are resumable, so stopping one never loses finished work.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

HEAVY = re.compile(r"gen_pairs\.py|mlx_lm (lora|fuse|convert)|scripts/train\.py|eval/generate\.py|eval/score\.py|scripts/export\.py")


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return ""


def stats():
    free = int(sysctl("kern.memorystatus_level") or 100)
    level = int(sysctl("kern.memorystatus_vm_pressure_level") or 1)   # 1 normal, 2 warn, 4 critical
    m = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage"))
    swap_gb = float(m.group(1)) / 1024 if m else 0.0
    return free, level, swap_gb


def other_heavy_jobs(me):
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    jobs = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if int(pid) in me or "guard.py" in cmd:
            continue
        if HEAVY.search(cmd):
            jobs.append(f"{pid} {cmd[:100]}")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/guard.log")
    ap.add_argument("--pause-free", type=int, default=20, help="pause when free memory %% drops below this")
    ap.add_argument("--max-swap-gb", type=float, default=3.0)
    ap.add_argument("--kill-after", type=int, default=45)
    ap.add_argument("--allow-concurrent", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    logf = open(a.log, "a", buffering=1)

    def log(msg):
        free, level, swap = stats()
        logf.write(f"{time.strftime('%H:%M:%S')} free={free}% pressure={level} swap={swap:.1f}G | {msg}\n")

    busy = other_heavy_jobs({os.getpid()})
    if busy and not a.allow_concurrent:
        log("REFUSED to start, another heavy job is running: " + " ; ".join(busy))
        print("guard: another heavy job is running, not starting:\n  " + "\n  ".join(busy), file=sys.stderr)
        return 3
    _, _, swap0 = stats()
    p = subprocess.Popen(["nice", "-n", "10", *cmd], start_new_session=True)
    log(f"START pid={p.pid}: {' '.join(cmd)[:200]}")
    paused_since, last_beat = None, 0.0
    try:
        while p.poll() is None:
            time.sleep(2)
            free, level, swap = stats()
            swap_grew = swap - swap0 > a.max_swap_gb
            tight = free < a.pause_free or level >= 2 or swap_grew
            critical = level >= 4 or free < max(5, a.pause_free - 10)
            if critical or (paused_since and time.time() - paused_since > a.kill_after and tight):
                log(f"STOPPING job (critical={critical}) to protect the system")
                os.killpg(p.pid, signal.SIGCONT)
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                return 4
            if tight and paused_since is None:
                os.killpg(p.pid, signal.SIGSTOP); paused_since = time.time()
                log("PAUSED job: memory tight")
            elif paused_since and free > a.pause_free + 8 and level == 1 and not swap_grew:
                os.killpg(p.pid, signal.SIGCONT); paused_since = None
                log("RESUMED job")
            if time.time() - last_beat > 30:
                log("ok" if paused_since is None else "paused"); last_beat = time.time()
    except KeyboardInterrupt:
        os.killpg(p.pid, signal.SIGTERM)
    log(f"EXIT code={p.returncode}")
    return p.returncode or 0


if __name__ == "__main__":
    sys.exit(main())
