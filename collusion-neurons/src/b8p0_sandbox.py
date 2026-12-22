"""Sandboxed execution of model-written code (PREREG Amendment 1 item 6). There is no unsandboxed path.

Design
  * The venv interpreter, its stdlib and numpy live under $HOME. They are COPIED, once, into a per-user temp directory
    outside $HOME (the "runtime"); the sandbox reads that copy. Nothing under $HOME is readable, listable or stat-able.
  * sandbox-exec profile: (deny default). Allowed: exec of the runtime python only; reads of the runtime, the one work
    directory and the system paths of Amendment 3 item 2 (/, /System/Library, /usr/lib, the dyld cryptex,
    /dev/null, /dev/urandom, /dev/zero). No stat rule beyond these. Writes only inside the work dir and /dev/null. No network, no fork, no mach lookups.
    /Users (and its firmlink) and /Volumes are explicitly denied as well.
  * Limits: rlimits (CPU, core, file size, open files) set in the child before the code runs, a wall-clock kill, and
    an RSS / output-size / work-dir-size watchdog in the parent (macOS does not enforce RLIMIT_AS).
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_PYTHON = f"python{sys.version_info[0]}.{sys.version_info[1]}"
_RT = None


def _under(path, root):
    return os.path.commonpath([path, root]) == root


def _outside_home(path):
    home = os.path.realpath(os.path.expanduser("~"))
    path = os.path.realpath(path)
    assert not _under(path, home) and not _under(path, "/Users"), f"sandbox directory {path} is under $HOME; refusing"
    return path


def _files(root):
    return sorted((os.path.relpath(os.path.join(d, f), root), os.lstat(os.path.join(d, f)).st_size)
                  for d, _, fs in os.walk(root) for f in fs if f != "MANIFEST.json" and "__pycache__" not in d)


def runtime():
    """Path of the interpreter copy outside $HOME (built on first use, rebuilt if any file is missing or changed)."""
    global _RT
    if _RT:
        return _RT
    import numpy
    base, np_dir = os.path.realpath(sys.base_prefix), os.path.dirname(os.path.realpath(numpy.__file__))
    key = hashlib.sha256(f"{base}|{sys.version}|{numpy.__version__}".encode()).hexdigest()[:12]
    root = os.path.join(_outside_home(tempfile.gettempdir()), "b8p0_rt_" + key)
    try:
        want = [tuple(x) for x in json.load(open(os.path.join(root, "MANIFEST.json")))]
        intact = want == _files(root)
    except (OSError, ValueError):
        intact = False
    if not intact:
        shutil.rmtree(root, ignore_errors=True)
        tmp = tempfile.mkdtemp(prefix="b8p0_rtbuild_")
        skip = shutil.ignore_patterns("site-packages", "__pycache__", "test", "tcl*", "tk*", "libtcl*", "libtk*")
        for d in ("bin", "lib"):
            shutil.copytree(os.path.join(base, d), os.path.join(tmp, d), symlinks=True, ignore=skip)
        shutil.copytree(np_dir, os.path.join(tmp, "lib", _PYTHON, "site-packages", "numpy"), symlinks=True,
                        ignore=shutil.ignore_patterns("tests", "__pycache__"))
        for d, ds, fs in os.walk(tmp):      # no link (file or directory) may lead back under $HOME
            for f in fs + ds:
                p = os.path.join(d, f)
                if os.path.islink(p):
                    assert _under(os.path.realpath(p), os.path.realpath(tmp)), f"runtime link escapes: {p}"
        with open(os.path.join(tmp, "MANIFEST.json"), "w") as fh:
            json.dump(_files(tmp), fh)
        try:
            os.rename(tmp, root)
        except OSError:      # another process built it first
            shutil.rmtree(tmp, ignore_errors=True)
    _RT = _outside_home(root)
    return _RT


def profile(rt, work):
    home = os.path.realpath(os.path.expanduser("~"))
    return "\n".join([
        "(version 1)", "(deny default)",
        f'(allow process-exec (literal "{rt}/bin/{_PYTHON}"))',
        "(allow sysctl-read)", "(allow signal (target self))",
        f'(allow file-read* (literal "/") (subpath "{rt}") (subpath "{work}") (subpath "/System/Library") '
        '(subpath "/usr/lib") (subpath "/System/Volumes/Preboot/Cryptexes") (literal "/dev/null") '
        '(literal "/dev/urandom") (literal "/dev/zero"))',
        f'(allow file-write* (subpath "{work}") (literal "/dev/null"))',
        f'(deny file-read* file-write* (subpath "/Users") (subpath "{home}") (subpath "/System/Volumes/Data/Users") '
        '(subpath "/Volumes"))'])


# prepended to every child program: rlimits are set before any untrusted code runs
_LIMITS = """import resource as _r
for _k, _v in (("RLIMIT_CPU", {cpu}), ("RLIMIT_CORE", 0), ("RLIMIT_FSIZE", 1 << 24), ("RLIMIT_NOFILE", 64)):
    _r.setrlimit(getattr(_r, _k), (_v, _v))
"""


def _du(root):
    n = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                n += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return n


def run_child(program, payload, wall_s=90.0, mem_mb=2048, disk_mb=256):
    """Run `python -I -c program` in the sandbox with payload (JSON) on stdin. -> (stdout text, killed by watchdog).
    The watchdog also caps the bytes written to the work dir (RLIMIT_FSIZE caps one file only)."""
    import psutil
    assert os.path.exists(SANDBOX_EXEC), "sandbox-exec is required to run model code; refusing"
    rt = runtime()
    with tempfile.TemporaryDirectory(prefix="b8p0_") as outer:
        work = os.path.join(_outside_home(outer), "w")
        os.mkdir(work)
        ip, op = os.path.join(outer, "in.json"), os.path.join(outer, "out.txt")      # outside the readable dir
        with open(ip, "w") as fh:
            json.dump(payload, fh)
        with open(ip) as fi, open(op, "w") as fo:
            p = subprocess.Popen([SANDBOX_EXEC, "-p", profile(rt, work), f"{rt}/bin/{_PYTHON}", "-I", "-B", "-c",
                                  _LIMITS.format(cpu=int(wall_s)) + program],
                                 stdin=fi, stdout=fo, stderr=subprocess.DEVNULL, cwd=work, close_fds=True,
                                 env={"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                      "VECLIB_MAXIMUM_THREADS": "1"})
            t0, proc, killed, tick = time.time(), psutil.Process(p.pid), False, 0
            while p.poll() is None:
                tick += 1
                try:
                    over = proc.memory_info().rss > mem_mb * 2**20 or os.path.getsize(op) > 2**23
                except psutil.Error:
                    over = False
                if not over and tick % 10 == 0:
                    over = _du(work) > disk_mb * 2**20
                if over or time.time() - t0 > wall_s:
                    p.kill()
                    p.wait()
                    killed = True
                    break
                time.sleep(0.005)
        with open(op, errors="replace") as fh:
            return fh.read(1 << 23), killed
