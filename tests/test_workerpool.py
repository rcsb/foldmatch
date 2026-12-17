"""The pool of the BLOSUM62 Stage 2 (foldmatch.search.workerpool): it returns every result or raises, and leaves no
process behind. Its use by align_candidates is tested in test_alignment.py."""
import contextlib
import multiprocessing
import multiprocessing.pool
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import unittest

from foldmatch.search import workerpool
from foldmatch.search.workerpool import WorkerPoolError, run_tasks

METHODS = [m for m in ("fork", "spawn") if m in multiprocessing.get_all_start_methods()]
BIG = 4 << 20                                             # bytes: far more than a pipe holds


def _nothing():
    pass


def _echo(task):
    return task


def _sleep(seconds):
    time.sleep(seconds)
    return seconds


def _pid(_):
    time.sleep(0.05)
    return os.getpid()


def _fail_at_3(task):
    if task == 3:
        raise KeyError("three")
    time.sleep(0.01)
    return task


def _unpicklable(_):
    return lambda: None


def _killed(task):
    if task == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    return task


def _killed_while_answering(task):
    """Task 3 is killed once its answer, larger than the pipe, is partly written."""
    if task != 3:
        return task
    threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGKILL)).start()
    write = os.write

    def stall(fd, data):
        n = write(fd, bytes(data[:1000]))
        time.sleep(60)
        return n
    multiprocessing.connection.Connection._write = staticmethod(stall)
    multiprocessing.connection.Connection._send.__defaults__ = (stall,)
    return b"x" * BIG


def _exit_7():
    os._exit(7)


@contextlib.contextmanager
def _deadline(seconds: float):
    def expired(*_):
        raise TimeoutError(f"still waiting after {seconds} s")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@unittest.skipIf(sys.platform == "win32", "no SIGKILL, no SIGALRM")
class RunTasksTest(unittest.TestCase):

    def setUp(self):
        deadline = _deadline(60)
        deadline.__enter__()
        self.addCleanup(deadline.__exit__, None, None, None)

    def tearDown(self):
        self.assertEqual(multiprocessing.active_children(), [], "a worker was left behind")

    def _run(self, fn, tasks, workers=3, method=METHODS[0], initializer=_nothing):
        return run_tasks(fn, tasks, workers=workers, context=multiprocessing.get_context(method),
                         initializer=initializer)

    def test_every_result_comes_back(self):
        big = [bytes([i]) * BIG for i in range(8)]        # tasks and results larger than the pipe
        for method in METHODS:
            with self.subTest(start_method=method):
                self.assertEqual(sorted(self._run(_echo, range(100), method=method)), list(range(100)))
                self.assertEqual(sorted(self._run(_echo, big, method=method)), big)
                self.assertEqual(self._run(_echo, [1], workers=8, method=method), [1])
                self.assertEqual(self._run(_echo, [], method=method), [])

    def test_tasks_start_in_order_and_results_come_as_they_complete(self):
        self.assertEqual(self._run(_sleep, [0.6, 0.3, 0.01], workers=3), [0.01, 0.3, 0.6])
        self.assertEqual(self._run(_echo, range(20), workers=1), list(range(20)))

    def test_the_workers_share_the_tasks(self):
        self.assertEqual(len(set(self._run(_pid, range(30), workers=3))), 3)

    def test_an_exception_ends_the_run(self):
        for method in METHODS:
            with self.subTest(start_method=method):
                with self.assertRaisesRegex(KeyError, "three") as ctx:
                    self._run(_fail_at_3, range(10_000), method=method)
                self.assertIn("_fail_at_3", str(ctx.exception.__cause__))      # the worker's traceback
        with self.assertRaises(multiprocessing.pool.MaybeEncodingError):
            self._run(_unpicklable, range(4))

    def test_a_killed_worker_is_an_error(self):
        for method in METHODS:
            with self.subTest(start_method=method):
                for fn in (_killed, _killed_while_answering):
                    with self.assertRaisesRegex(WorkerPoolError, "killed by SIGKILL without returning its task"):
                        self._run(fn, range(8), method=method)

    def test_a_worker_that_cannot_start_is_an_error(self):
        for method in METHODS:
            with self.subTest(start_method=method):
                with self.assertRaisesRegex(WorkerPoolError, "exit code 7 before it was ready"):
                    self._run(_echo, range(8), method=method, initializer=_exit_7)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_that_ignore_sigterm_are_stopped(self):
        previous = signal.signal(signal.SIGTERM, lambda *_: None)          # as uvicorn's; fork workers inherit it
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        self.assertEqual(len(self._run(_echo, range(8), method="fork")), 8)
        with self.assertRaises(WorkerPoolError):
            self._run(_killed, range(8), method="fork")

    def test_no_open_files_are_left(self):
        count = lambda: len(os.listdir("/dev/fd"))  # noqa: E731
        self._run(_echo, range(8))
        before = count()
        for _ in range(3):
            self._run(_echo, range(8))
            with self.assertRaises(WorkerPoolError):
                self._run(_killed, range(8))
        self.assertLessEqual(count(), before)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_too_few_open_files_for_every_worker(self):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        for spare in (20, 21, 22, 23, 24):                # the limit is met at each step of starting a worker
            with self.subTest(spare=spare):
                resource.setrlimit(resource.RLIMIT_NOFILE, (max(map(int, os.listdir("/dev/fd"))) + spare, hard))
                try:
                    with self.assertLogs(workerpool.logger, "WARNING") as logs:
                        got = self._run(_echo, range(200), workers=64, method="fork")
                finally:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
                self.assertEqual(sorted(got), list(range(200)))
                self.assertRegex(logs.output[0], r"going on with \d+ workers")

    def test_the_workers_end_with_a_killed_parent(self):
        """The workers of a killed process (a service that aligns, say) do not stay behind, and an idle one does not
        wait for those that are still in a task."""
        for method in METHODS:
            with self.subTest(start_method=method):
                proc = subprocess.Popen([sys.executable, "-c", _KILLED_PARENT, os.path.dirname(__file__), method],
                                        stdout=subprocess.PIPE, text=True)
                pids = [int(pid) for pid in proc.stdout.readline().split()]
                self.addCleanup(lambda pids=pids: [os.kill(pid, signal.SIGKILL) for pid in pids if _alive(pid)])
                proc.wait()
                self.assertEqual(len(pids), 3)
                start = time.monotonic()
                left = {}
                for count in (1, 0):
                    while sum(map(_alive, pids)) > count and time.monotonic() < start + 25:
                        time.sleep(0.05)
                    left[count] = time.monotonic() - start
                proc.stdout.close()
                self.assertFalse(any(map(_alive, pids)), "workers outlived their parent")
                self.assertGreater(left[0], left[1] + 2)


# argv: the tests folder, the start method. Killed 3 s in, when two workers are in a task that ends a second later and
# the third in one that takes much longer.
_KILLED_PARENT = """
import multiprocessing, os, sys, threading, time
sys.path.insert(0, sys.argv[1])
from test_workerpool import _nothing, _sleep
from foldmatch.search.workerpool import run_tasks

def kill():
    time.sleep(3)
    print(*[p.pid for p in multiprocessing.active_children()], flush=True)
    os.kill(os.getpid(), 9)

threading.Thread(target=kill, daemon=True).start()
run_tasks(_sleep, [9, 4, 4, 4], workers=3, context=multiprocessing.get_context(sys.argv[2]), initializer=_nothing)
"""


if __name__ == "__main__":
    unittest.main()
