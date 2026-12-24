"""Tests of main_sync.py on real git repositories in a temp folder (a bare origin, the shared checkout, and a second
clone that plays the merged PRs). Run: python3 -B scripts/test_main_sync.py"""
import os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_sync as M

ENV = dict(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null", GIT_AUTHOR_NAME="a", GIT_AUTHOR_EMAIL="a@example.invalid",
           GIT_COMMITTER_NAME="a", GIT_COMMITTER_EMAIL="a@example.invalid")


class Sync(unittest.TestCase):
    def setUp(self):
        self.t = os.path.realpath(tempfile.mkdtemp(prefix="mainsync."))
        p = mock.patch.dict(os.environ, ENV)
        p.start()
        self.addCleanup(shutil.rmtree, self.t)
        self.addCleanup(p.stop)
        self.top, self.pr, self.origin = (os.path.join(self.t, x) for x in ("top", "pr", "origin.git"))
        self.run_("git", "init", "-q", "--bare", "-b", "main", self.origin, cwd=self.t)
        self.run_("git", "clone", "-q", self.origin, self.top, cwd=self.t)
        self.g("checkout", "-q", "-b", "main")
        for f in ("ledger.md", "code.py", "other.py", "staged.py"):
            self.put(f, f + " v1\n")
        self.put(".gitignore", "*.log\n")
        self.g("add", "-A")
        self.g("commit", "-q", "-m", "init")
        self.g("push", "-q", "origin", "main")
        self.run_("git", "clone", "-q", self.origin, self.pr, cwd=self.t)

    def run_(self, *a, cwd):
        return subprocess.run(a, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    def g(self, *a, cwd=None):
        return self.run_("git", *a, cwd=cwd or self.top)

    def put(self, f, text, cwd=None):
        path = os.path.join(cwd or self.top, f)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as h:
            h.write(text)

    def get(self, f):
        with open(os.path.join(self.top, f)) as h:
            return h.read()

    def local(self, f, text, msg):
        self.put(f, text)
        self.g("add", f)
        self.g("commit", "-q", "-m", msg, "--", f)
        return self.g("rev-parse", "HEAD")

    def merged_pr(self, f="new_tool.py", text="tool\n"):
        self.g("pull", "-q", "--ff-only", cwd=self.pr)
        self.put(f, text, cwd=self.pr)
        self.g("add", "-A", cwd=self.pr)
        self.g("commit", "-q", "-m", "A pull request", cwd=self.pr)
        self.g("push", "-q", "origin", "main", cwd=self.pr)

    def dirty(self):
        """Ledger edited, one change staged, one staged AND edited again, one untracked, one ignored."""
        self.put("ledger.md", "ledger uncommitted\n")
        self.put("staged.py", "staged\n")
        self.g("add", "staged.py")
        self.put("other.py", "index version\n")
        self.g("add", "other.py")
        self.put("other.py", "worktree version\n")
        self.put("notes.txt", "untracked\n")
        self.put("x.log", "ignored\n")

    def local_state(self):
        return (self.g("status", "--porcelain", "--ignored"), self.g("diff"), self.g("diff", "--cached"), self.get("notes.txt"), self.get("x.log"))

    def sync(self):
        rc, msg = M.sync(self.top)
        self.assertEqual(self.g("stash", "list"), "")
        self.assertEqual(len(self.g("worktree", "list").splitlines()), 1)
        self.assertFalse(os.path.exists(self.top + "/.git/index.lock"))
        self.g("fsck", "--no-dangling")
        return rc, msg

    def remote(self):
        return self.g("rev-parse", "main", cwd=self.origin)

    def head(self):
        return self.g("rev-parse", "main")

    def test_in_step_and_ahead(self):
        self.dirty()
        before = self.local_state()
        self.assertEqual(self.sync(), (0, "already in step with origin"))
        self.g("stash", "list")
        new = self.local("code.py", "code v2\n", "Local")
        self.assertEqual(self.sync(), (0, "pushed"))
        self.assertEqual((self.remote(), self.head()), (new, new))
        self.assertEqual(self.local_state(), before)

    def test_behind_fast_forwards_a_dirty_tree(self):
        self.dirty()
        before = self.local_state()
        self.merged_pr()
        self.assertEqual(self.sync(), (0, "fast-forwarded"))
        self.assertEqual(self.head(), self.remote())
        self.assertEqual((self.get("new_tool.py"), self.local_state()), ("tool\n", before))

    def test_diverged_dirty_rebases_without_a_merge_commit(self):
        old = self.local("code.py", "code v2\n", "Local one")
        old = self.local("extra.py", "extra\n", "Local two")
        self.dirty()
        before = self.local_state()
        self.merged_pr()
        self.assertEqual(self.sync(), (0, "rebased"))
        self.assertEqual(self.head(), self.remote())
        self.assertEqual(self.g("log", "--format=%s"), "Local two\nLocal one\nA pull request\ninit")
        self.assertEqual(self.g("log", "--merges", "--format=%s"), "")
        self.assertEqual(self.g("log", "-1", "--format=%an|%cn <%ce>"), "a|Soumil Bhandari <soumil.bhandari@gmail.com>")
        self.assertEqual((self.get("code.py"), self.get("extra.py"), self.get("new_tool.py")), ("code v2\n", "extra\n", "tool\n"))
        self.assertEqual(self.local_state(), before)
        self.assertEqual(self.g("rev-parse", f"refs/main-sync/{old[:12]}"), old)
        self.assertNotIn("main-sync", self.g("for-each-ref", cwd=self.origin))
        self.assertEqual(self.sync(), (0, "already in step with origin"))

    def test_cited_commits_keep_their_ids(self):
        for how in ("tracked", "record", "ref"):
            with self.subTest(how):
                old = self.local("code.py", f"code {how}\n", "Local " + how)
                if how == "record":
                    self.put("collusion-neurons/queue/done/j.json", '{"commit": "%s"}' % old)
                elif how == "tracked":
                    self.put("ledger.md", f"frozen at {old[:7]}\n")
                else:
                    self.g("tag", "pin")
                self.merged_pr(text=how)
                rc, msg = self.sync()
                self.assertEqual((rc, msg[:6]), (0, "merged"), msg)
                self.assertTrue(M.ancestor(old, self.remote(), self.top))
                self.assertEqual(self.head(), self.remote())
                self.assertEqual(self.g("log", "-1", "--format=%s|%an|%cn"), "Merge pull requests from origin|Soumil Bhandari|Soumil Bhandari")
                self.g("checkout", "-q", "--", "ledger.md")

    def test_local_change_in_the_way_pushes_but_leaves_the_checkout(self):
        old = self.local("extra.py", "extra\n", "Local")
        self.put("code.py", "someone is editing\n")
        self.merged_pr("code.py", "code from the PR\n")
        before = self.g("status", "--porcelain")
        rc, msg = self.sync()
        self.assertEqual(rc, 3, msg)
        self.assertEqual((self.head(), self.get("code.py"), self.g("status", "--porcelain")), (old, "someone is editing\n", before))
        self.assertEqual(self.g("log", "--format=%s", "main", cwd=self.origin), "Local\nA pull request\ninit")
        # another local commit on the old base, then the edit is dropped: the next run sends it once and catches up
        self.local("later.py", "later\n", "Later")
        self.g("checkout", "-q", "--", "code.py")
        self.assertEqual(self.sync()[0], 0)
        self.assertEqual(self.g("log", "--format=%s"), "Later\nLocal\nA pull request\ninit")
        self.assertEqual((self.head(), self.get("code.py")), (self.remote(), "code from the PR\n"))

    def test_staged_change_in_the_way(self):
        self.put("code.py", "staged edit\n")
        self.g("add", "code.py")
        self.merged_pr("code.py", "code from the PR\n")
        old = self.head()
        self.assertEqual(self.sync()[0], 3)
        self.assertEqual((self.head(), self.g("show", ":code.py")), (old, "staged edit"))

    def test_untracked_or_ignored_file_is_never_overwritten(self):
        for f in ("new_tool.py", "keep.log"):
            with self.subTest(f):
                self.put(f, "mine\n")
                old = self.head()
                self.g("pull", "-q", "--ff-only", cwd=self.pr)
                self.put(f, "theirs\n", cwd=self.pr)
                self.g("add", "-f", f, cwd=self.pr)
                self.g("commit", "-q", "-m", "PR", cwd=self.pr)
                self.g("push", "-q", "origin", "main", cwd=self.pr)
                rc, msg = self.sync()
                self.assertEqual((rc, self.head(), self.get(f)), (3, old, "mine\n"), msg)
                os.remove(os.path.join(self.top, f))
                self.assertEqual((self.sync()[0], self.get(f)), (0, "theirs\n"))

    def test_conflict_changes_nothing(self):
        old = self.local("code.py", "mine\n", "Local")
        self.dirty()
        before = self.local_state()
        for cite in (False, True):
            if cite:
                self.g("tag", "pin")
            self.merged_pr("code.py", f"theirs {cite}\n")
            remote = self.remote()
            with self.assertRaisesRegex(M.Stop, "conflict"):
                self.sync()
            self.assertEqual((self.head(), self.remote(), self.local_state()), (old, remote, before))
            self.assertEqual(len(self.g("worktree", "list").splitlines()), 1)

    def test_refused_push_changes_nothing(self):
        old = self.local("extra.py", "extra\n", "Local")
        self.merged_pr()
        remote = self.remote()
        self.put(".git/hooks/pre-push", "#!/bin/sh\nexit 1\n")
        os.chmod(self.top + "/.git/hooks/pre-push", 0o755)
        with self.assertRaisesRegex(M.Stop, "push failed"):
            self.sync()
        self.assertEqual((self.head(), self.remote()), (old, remote))

    def test_other_git_activity(self):
        self.merged_pr()
        old = self.head()
        self.put(".git/index.lock", "")                         # another session is committing
        self.assertEqual(M.sync(self.top)[0], 3)
        self.assertTrue(os.path.exists(self.top + "/.git/index.lock"))
        os.remove(self.top + "/.git/index.lock")
        self.put(".git/MERGE_HEAD", old + "\n")
        self.assertEqual(M.sync(self.top)[0], 3)
        os.remove(self.top + "/.git/MERGE_HEAD")
        self.assertEqual(self.head(), old)
        self.g("checkout", "-q", "-b", "topic")
        with self.assertRaisesRegex(M.Stop, "not on main"):
            self.sync()

    def test_commit_made_meanwhile_is_not_lost(self):
        old = self.local("extra.py", "extra\n", "Local")
        self.merged_pr()
        real, made = M.join, []

        def join(*a):
            r = real(*a)
            made.append(self.local("later.py", "later\n", "Meanwhile"))
            return r
        with mock.patch.object(M, "join", join):
            self.assertEqual(self.sync()[0], 3)
        self.assertEqual(self.head(), made[0])
        self.assertEqual(self.sync()[0], 0)
        self.assertEqual(self.g("log", "--format=%s"), "Meanwhile\nLocal\nA pull request\ninit")

    def test_failed_move_restores_main(self):
        old = self.head()
        self.merged_pr()
        real, n = M.git, []

        def git(*a, **k):
            if a[0] == "read-tree" and "-n" not in a:
                n.append(1)
                raise M.Stop("disk full")
            return real(*a, **k)
        with mock.patch.object(M, "git", git):
            self.assertEqual(self.sync()[0], 3)
        self.assertEqual((n, self.head(), self.g("status", "--porcelain")), ([1], old, ""))


if __name__ == "__main__":
    unittest.main()
