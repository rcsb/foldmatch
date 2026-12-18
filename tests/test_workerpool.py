"""The pool of the BLOSUM62 Stage 2 (foldmatch.search.workerpool): it returns every result or raises, and leaves no
process behind. Its use by align_candidates is tested in test_alignment.py."""
import contextlib
import multiprocessing
import multiprocessing.pool
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import unittest
import warnings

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


class _Expired(Exception):
    """Not an OSError (as TimeoutError is), which the pool would take for a lost worker."""


@contextlib.contextmanager
def _deadline(seconds: float):
    def expired(*_):
        raise _Expired(f"still waiting after {seconds} s")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _ForkWhileStarting:
    """The fork context, with a process forked (as another thread of the caller could) right after the first
    worker's pipe is made: it lives 30 s and holds that worker's end of the pipe."""

    def __init__(self):
        self.context = multiprocessing.get_context("fork")
        self.others = []

    def __getattr__(self, name):
        return getattr(self.context, name)

    def Pipe(self):
        ends = self.context.Pipe()
        if not self.others:
            other = self.context.Process(target=time.sleep, args=(30,), daemon=True)
            other.start()
            self.others.append(other)
        return ends


class _OneForkAtATime:
    """The fork context, whose workers start one at a time across threads. Once filelock (4.6 and later) has been
    used in a process, os.fork raises RuntimeError while another thread is forking."""

    lock = threading.Lock()

    def __init__(self):
        self.context = multiprocessing.get_context("fork")

    def __getattr__(self, name):
        return getattr(self.context, name)

    def Process(self, *args, **kwargs):
        process = self.context.Process(*args, **kwargs)
        start = process.start

        def start_alone():
            with self.lock:
                start()
        process.start = start_alone
        return process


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

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_killed_worker_whose_pipe_is_held_elsewhere_is_an_error(self):
        """Its pipe does not end, so its exit code tells; before, the run waited until the other process ended."""
        context = _ForkWhileStarting()
        try:
            start = time.monotonic()
            with self.assertRaisesRegex(WorkerPoolError, "killed by SIGKILL without returning its task"):
                run_tasks(_killed, range(8), workers=1, context=context, initializer=_nothing)
            self.assertLess(time.monotonic() - start, 10)
        finally:
            for other in context.others:
                other.kill()
                other.join()

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_reaped_elsewhere(self):
        """With SIGCHLD ignored the workers' exit codes are unknown: a run still returns its results, and a killed
        worker still raises WorkerPoolError, also when its pipe is held elsewhere. Process.close() refused such
        workers and failed the run."""
        proc = subprocess.run([sys.executable, "-c", _SIGCHLD_IGNORED, os.path.dirname(__file__)],
                              capture_output=True, text=True, timeout=50)
        self.assertEqual(proc.stdout.split(), ["results", "WorkerPoolError", "WorkerPoolError"], proc.stderr)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_several_threads_at_once(self):
        """Each thread's multiprocessing cleanup reaps the others' workers now and then. The runs overlap; their
        forks do not (_OneForkAtATime)."""
        errors = []
        stop = time.monotonic() + 3
        context = _OneForkAtATime()

        def run():
            while time.monotonic() < stop and not errors:
                try:
                    results = run_tasks(_echo, range(8), workers=4, context=context, initializer=_nothing)
                    self.assertEqual(sorted(results), list(range(8)))
                except BaseException as exc:  # noqa: BLE001  (reported below)
                    errors.append(exc)
        threads = [threading.Thread(target=run) for _ in range(4)]
        with warnings.catch_warnings():
            # forking from several threads is the point here
            warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(errors, [])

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


def _raise_key_error(task):
    raise KeyError(task)


@unittest.skipIf(sys.platform == "win32", "no SIGKILL, no SIGALRM")
class WorkerPoolTest(unittest.TestCase):
    """The persistent pool (spawn workers, as the esm-codes Stage 2 uses it)."""

    def setUp(self):
        self.addCleanup(self._nothing_left)                # the last cleanup: after the pools are closed
        deadline = _deadline(60)
        deadline.__enter__()
        self.addCleanup(deadline.__exit__, None, None, None)

    def _nothing_left(self):
        self.assertEqual(multiprocessing.active_children(), [], "a worker was left behind")
        self.assertEqual([t.name for t in threading.enumerate() if t.name.startswith("foldmatch")], [])

    def _pool(self, size=3, initializer=_nothing):
        pool = workerpool.WorkerPool(size, context=multiprocessing.get_context("spawn"), initializer=initializer)
        self.addCleanup(pool.close)
        return pool

    def _take(self, done, n):
        got = {}
        for _ in range(n):
            tag, ok, value = done.get()
            if ok is None:
                raise value
            got[tag] = workerpool.answer(value) if ok else value
        return got

    def test_every_result_comes_back(self):
        """Tasks and answers far larger than a pipe, two tasks per worker at a time: no wait on either side."""
        pool = self._pool()
        done = queue.SimpleQueue()
        big = [bytes([i]) * BIG for i in range(12)]
        for k, task in enumerate(big):
            pool.submit(_echo, task, k, done)
        self.assertEqual(self._take(done, 12), dict(enumerate(big)))
        for k in range(200):
            pool.submit(_echo, k, k, done)
        self.assertEqual(self._take(done, 200), {k: k for k in range(200)})
        self.assertEqual(pool.processes, 3)

    def test_the_workers_start_as_they_are_needed(self):
        pool = self._pool(4)
        done = queue.SimpleQueue()
        pool.submit(_echo, 1, 1, done)
        self.assertEqual(self._take(done, 1), {1: 1})
        self.assertEqual(pool.processes, 1)
        pool.submit(_echo, 2, 2, done)                 # the worker is idle again: no new one
        self.assertEqual(self._take(done, 1), {2: 2})
        self.assertEqual(pool.processes, 1)
        for k in range(3):
            pool.submit(_sleep, 0.3, k, done)
        self.assertEqual(self._take(done, 3), {k: 0.3 for k in range(3)})
        self.assertEqual(pool.processes, 3)
        for k in range(8):
            pool.submit(_sleep, 0.1, k, done)
        self._take(done, 8)
        self.assertEqual(pool.processes, 4)

    def test_a_task_error_is_its_answer_and_the_pool_goes_on(self):
        pool = self._pool()
        done = queue.SimpleQueue()
        pool.submit(_raise_key_error, "three", "a", done)
        tag, ok, value = done.get()
        self.assertEqual((tag, ok), ("a", True))
        with self.assertRaisesRegex(KeyError, "three") as ctx:
            workerpool.answer(value)
        self.assertIn("_raise_key_error", str(ctx.exception.__cause__))           # the worker's traceback
        pool.submit(lambda x: x, 1, "b", done)                                   # not picklable
        tag, ok, value = done.get()
        self.assertEqual((tag, ok), ("b", False))
        self.assertIsInstance(value, Exception)
        pool.submit(_unpicklable, 1, "c", done)
        with self.assertRaises(multiprocessing.pool.MaybeEncodingError):
            workerpool.answer(done.get()[2])
        pool.submit(_echo, 4, "d", done)
        self.assertEqual(self._take(done, 1), {"d": 4})

    def test_cancel_drops_the_tasks_not_sent(self):
        pool = self._pool(1)
        old, new = queue.SimpleQueue(), queue.SimpleQueue()
        for k in range(10):
            pool.submit(_sleep, 0.3, k, old)
        time.sleep(0.6)                                 # the worker holds two tasks; the rest wait in the parent
        pool.cancel(old)
        pool.submit(_echo, "next", "next", new)
        self.assertEqual(self._take(new, 1), {"next": "next"})
        got = []
        while not old.empty():
            got.append(old.get()[0])
        self.assertLessEqual(len(got), 4, got)          # the ones sent before the cancel, and none after
        self.assertEqual(got, sorted(got))

    def test_a_lost_worker_stops_the_pool(self):
        for fn in (_killed, _killed_while_answering):
            with self.subTest(fn=fn.__name__):
                pool = self._pool()
                done, other = queue.SimpleQueue(), queue.SimpleQueue()
                for k in range(8):
                    pool.submit(fn, k, k, done)
                pool.submit(_sleep, 5, "other", other)
                errors = []
                while not errors:
                    tag, ok, value = done.get()
                    if ok is None:
                        errors.append(value)
                self.assertIsInstance(errors[0], WorkerPoolError)
                self.assertRegex(str(errors[0]), "killed by SIGKILL without returning its task")
                self.assertEqual(other.get()[1:], (None, errors[0]))         # every caller with a task is told
                with self.assertRaises(WorkerPoolError):
                    pool.submit(_echo, 1, 1, done)
                pool.close()

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_killed_worker_whose_pipe_is_held_elsewhere_is_an_error(self):
        """As in run_tasks: its pipe does not end, so its exit code tells."""
        context = _ForkWhileStarting()
        self.addCleanup(lambda: [(other.kill(), other.join()) for other in context.others])
        with warnings.catch_warnings():
            # the pool's thread runs while the fork context starts the other process and the worker
            warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
            pool = workerpool.WorkerPool(1, context=context, initializer=_nothing)
            self.addCleanup(pool.close)
            done = queue.SimpleQueue()
            start = time.monotonic()
            for k in range(8):
                pool.submit(_killed, k, k, done)
            while True:
                tag, ok, value = done.get()
                if ok is None:
                    break
        self.assertLess(time.monotonic() - start, 10)
        self.assertRegex(str(value), "killed by SIGKILL without returning its task")

    def test_a_worker_that_cannot_start_is_an_error(self):
        pool = self._pool(initializer=_exit_7)
        done = queue.SimpleQueue()
        pool.submit(_echo, 1, 1, done)
        tag, ok, value = done.get()
        self.assertIsNone(ok)
        self.assertRegex(str(value), "exit code 7 before it was ready")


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


# argv: the tests folder. A process of its own: workers whose exit codes are unknown stay among multiprocessing's
# children for good, which the other tests check.
_SIGCHLD_IGNORED = """
import multiprocessing, signal, sys
sys.path.insert(0, sys.argv[1])
from test_workerpool import _ForkWhileStarting, _echo, _killed, _nothing
from foldmatch.search.workerpool import WorkerPoolError, run_tasks

signal.signal(signal.SIGCHLD, signal.SIG_IGN)
context = multiprocessing.get_context("fork")
if sorted(run_tasks(_echo, range(8), workers=3, context=context, initializer=_nothing)) == list(range(8)):
    print("results")
try:
    run_tasks(_killed, range(8), workers=3, context=context, initializer=_nothing)
except WorkerPoolError:
    print("WorkerPoolError")
held = _ForkWhileStarting()                               # its exit code unknown, its pipe held elsewhere
try:
    run_tasks(_killed, range(8), workers=1, context=held, initializer=_nothing)
except WorkerPoolError:
    print("WorkerPoolError")
finally:
    held.others[0].kill()
"""


if __name__ == "__main__":
    unittest.main()
