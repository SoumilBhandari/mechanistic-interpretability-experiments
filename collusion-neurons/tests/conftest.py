"""Everything the tests write with tempfile goes in one folder per pytest run, removed when the run ends (left-over test
folders filled the disk on 2026-12-24). A file run directly, without pytest, has to clean up after itself."""
import atexit, shutil, tempfile

tempfile.tempdir = tempfile.mkdtemp(prefix="cn_tests_")
atexit.register(shutil.rmtree, tempfile.tempdir, ignore_errors=True)
