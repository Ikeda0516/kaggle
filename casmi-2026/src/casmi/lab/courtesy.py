"""Wait while the chain computes on this GPU.

The chain's ICEBERG and GLACIER stages have time limits of their own.
Two lab workers on the same GPU slowed them from 70 to 9 predictions a
second, and the sets b1n6 to b1n8 failed on 11-29. So a worker asks,
every PERIOD seconds, whether such a stage runs on its GPU, and holds
its training until the stage ends. Anything unreadable counts as
"nobody is there".
"""

import os
import re
import subprocess
import time

MARKS = ("ice_runner.py", "gl_runner.py", "glb_driver.py")
PERIOD = 20.0
READ = 20.0
BLIND = 1800.0
LONGEST = 3 * 3600.0


def gpu_apps(gpu):
    """Return the process ids that compute on a GPU, None if unreadable.

    A reading that hangs is killed and left alone: waiting for it could
    take as long as the driver hangs.
    """
    cmd = ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid"]
    cmd += ["--format=csv,noheader,nounits"]
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = p.communicate(timeout=READ)
    except subprocess.TimeoutExpired:
        p.kill()
        raise
    if p.returncode != 0:
        return None
    lines = (x.strip() for x in out.splitlines())
    return [int(x) for x in lines if re.fullmatch(r"[0-9]{1,9}", x)]


def command_of(pid):
    """Return the command line of a process, "" if it is gone."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            line = f.read(65536).replace(b"\0", b" ")
    except OSError:
        return ""
    return line.decode("utf-8", "replace")


def start_of(pid):
    """Return the start time of a process, 0 if it is gone."""
    try:
        with open(
            f"/proc/{pid}/stat", encoding="utf-8", errors="replace"
        ) as f:
            return int(f.read().rpartition(")")[2].split()[19])
    except (OSError, ValueError, IndexError):
        return 0


class Courtesy:
    """The chain's stages on one GPU, as one worker sees them."""

    def __init__(
        self,
        gpu=None,
        apps=gpu_apps,
        command=command_of,
        start=start_of,
        clock=time.monotonic,
        sleep=time.sleep,
        longest=LONGEST,
    ):
        self.gpu = str(gpu or "")
        self.apps, self.command, self.start = apps, command, start
        self.clock, self.sleep = clock, sleep
        self.longest = longest
        self.asked = None
        self.blind = None
        self.ignored = set()

    @classmethod
    def here(cls):
        """Return the courtesy for the GPU of this process."""
        return cls(os.environ.get("CUDA_VISIBLE_DEVICES"))

    def stages(self):
        """Return the chain's GPU stages here, None if unreadable."""
        if not re.fullmatch(r"[0-9]{1,2}", self.gpu):
            return None
        if self.blind is not None and self.clock() < self.blind:
            return None
        try:
            pids = self.apps(self.gpu)
            if pids is None:
                return None
            found = set()
            for pid in pids:
                words = (self.command(pid) or "").split()
                if any(os.path.basename(w) in MARKS for w in words[:4]):
                    found.add((pid, self.start(pid)))
            return found
        except subprocess.TimeoutExpired:
            self.blind = self.clock() + BLIND
            return None
        except Exception:  # noqa: BLE001  (unreadable: nobody is there)
            return None

    def there(self):
        """Return the stages that were not waited out already."""
        now = self.stages()
        if now is None:
            return set()
        self.ignored &= now
        return now - self.ignored

    def nap(self, stop):
        """Sleep one period, a second at a time."""
        end = self.clock() + PERIOD
        while self.clock() < end and not stop():
            self.sleep(1.0)

    def wait(self, beat, stop):
        """Hold until the stages end; return the seconds that passed."""
        first = self.clock()
        if self.asked is not None and first - self.asked < PERIOD:
            return 0
        self.asked, since = first, {}
        stages = self.there()
        if not stages:
            return 0
        while stages and not stop():
            now = self.clock()
            for x in stages:
                if now - since.setdefault(x, now) > self.longest:
                    self.ignored.add(x)
            beat()
            self.nap(stop)
            stages = self.there()
        self.asked = self.clock()
        return self.asked - first
