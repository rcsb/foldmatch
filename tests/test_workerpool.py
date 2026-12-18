"""The pool of the BLOSUM62 Stage 2 (foldmatch.search.workerpool): it returns every result or raises, and leaves no
process behind. Its use by align_candidates is tested in test_alignment.py."""
import contextlib
import gc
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
    """Task 3 is killed once its length and 1000 bytes of its answer, larger than the pipe, are written."""
    if task != 3:
        return task
    threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGKILL)).start()
    write = os.write

    def stall(fd, data):
        if len(data) <= 8:                                # the answer's length, which goes first
            return write(fd, data)
        n = write(fd, bytes(data[:1000]))
        time.sleep(60)
        return n
    multiprocessing.connection.Connection._write = staticmethod(stall)
    multiprocessing.connection.Connection._send.__defaults__ = (stall,)
    return b"x" * BIG


def _exit_7():
    os._exit(7)


def _pid_after(seconds):
    time.sleep(seconds)
    return os.getpid()


def _die(_):
    os.kill(os.getpid(), signal.SIGKILL)


def _system_exit(_):
    raise SystemExit(3)


def _die_after_answering(task):
    """Task 0 is answered, then its worker is killed before it reads the next."""
    if task == 0:
        send = multiprocessing.connection.Connection.send

        def send_then_die(self, obj):
            send(self, obj)
            os.kill(os.getpid(), signal.SIGKILL)
        multiprocessing.connection.Connection.send = send_then_die
    return len(task) if isinstance(task, bytes) else task


def _no_memory_for_the_second_task():
    """A worker setup whose task reader runs out of memory (MemoryError) at the second task."""
    recv_bytes = multiprocessing.connection.Connection.recv_bytes
    calls = []

    def failing(self, maxlength=None):
        calls.append(1)
        if len(calls) > 1:
            raise MemoryError("no memory for the task")
        return recv_bytes(self, maxlength)
    multiprocessing.connection.Connection.recv_bytes = failing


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
        self.workers = []                                 # the processes started through it, in order

    def __getattr__(self, name):
        return getattr(self.context, name)

    def Process(self, *args, **kwargs):
        process = self.context.Process(*args, **kwargs)
        self.workers.append(process)
        return process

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
    def test_a_task_sent_to_a_killed_worker_whose_pipe_is_held_elsewhere(self):
        """A task larger than the pipe, sent to a worker killed since its answer: the pipe does not end, and the
        send waited for ever."""
        context = _ForkWhileStarting()
        try:
            start = time.monotonic()
            with self.assertRaisesRegex(WorkerPoolError, "killed by SIGKILL without returning its task"):
                run_tasks(_die_after_answering, [0, b"x" * BIG], workers=1, context=context, initializer=_nothing)
            self.assertLess(time.monotonic() - start, 10)
        finally:
            for other in context.others:
                other.kill()
                other.join()

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_killed_worker_whose_pipe_is_held_elsewhere_is_found_while_others_answer(self):
        """The check of exit codes does not wait for a second in which no worker answers."""
        context = _ForkWhileStarting()
        killer = threading.Timer(1.0, lambda: os.kill(context.workers[0].pid, signal.SIGKILL))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
                killer.start()
                start = time.monotonic()
                with self.assertRaisesRegex(WorkerPoolError, "killed by SIGKILL without returning its task"):
                    run_tasks(_sleep, [0.02] * 500, workers=2, context=context, initializer=_nothing)  # 10 s
                self.assertLess(time.monotonic() - start, 5)
        finally:
            killer.join()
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
        for k in range(3):                              # the first worker takes one; two more start for the rest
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
        """The tasks a worker holds are still answered; the others are dropped."""
        pool = self._pool(1)
        old, new = queue.SimpleQueue(), queue.SimpleQueue()
        for k in range(10):
            pool.submit(_sleep, 0.3, k, old)
        got = [self._take(old, 1).popitem()[0]]         # the worker held the next task already, maybe the one after
        pool.cancel(old)
        pool.submit(_echo, "next", "next", new)
        self.assertEqual(self._take(new, 1), {"next": "next"})    # answered after those the worker held
        while not old.empty():
            got.append(old.get()[0])
        self.assertIn(got, ([0, 1], [0, 1, 2]))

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

    def test_close_answers_the_waiting_callers(self):
        """A caller waiting on its done queue when another thread closes the pool is told, once."""
        pool = self._pool(1)
        done = queue.SimpleQueue()
        for k in range(3):
            pool.submit(_sleep, 5, k, done)
        closer = threading.Timer(1.0, pool.close)
        closer.start()
        self.addCleanup(closer.join)
        tag, ok, value = done.get(timeout=20)
        self.assertIsNone(ok)
        self.assertIsInstance(value, WorkerPoolError)
        self.assertRegex(str(value), "closed before this task was answered")
        closer.join()
        self.assertTrue(done.empty())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.submit(_echo, 1, 1, done)

    def test_each_worker_takes_one_task_while_others_start(self):
        """The tasks come longest first: on a new pool, the first worker ready must not take the two longest."""
        pool = self._pool(4)
        done = queue.SimpleQueue()
        for k in range(4):
            pool.submit(_pid_after, 1.0, k, done)
        for k in range(4, 12):
            pool.submit(_pid_after, 0.01, k, done)
        got = self._take(done, 12)
        self.assertEqual(len({got[k] for k in range(4)}), 4, got)

    def test_a_worker_whose_task_reader_fails_ends(self):
        """It does not stay alive waiting for a task it could not read."""
        pool = self._pool(1, initializer=_no_memory_for_the_second_task)
        done = queue.SimpleQueue()
        for k in range(3):
            pool.submit(_sleep, 0.5, k, done)
        while True:
            tag, ok, value = done.get(timeout=20)
            if ok is None:
                break
        self.assertRegex(str(value), "exit code 1 without returning its task")

    def test_a_task_that_raises_system_exit_is_answered(self):
        """As in the executor: SystemExit is the task's answer, not the worker's end."""
        pool = self._pool(1)
        done = queue.SimpleQueue()
        pool.submit(_system_exit, 1, "exit", done)
        tag, ok, value = done.get(timeout=20)
        self.assertEqual((tag, ok), ("exit", True))
        with self.assertRaises(SystemExit):
            workerpool.answer(value)
        pool.submit(_echo, 2, "next", done)
        self.assertEqual(self._take(done, 1), {"next": 2})
        self.assertEqual(pool.processes, 1)

    def test_a_dropped_pool_is_closed(self):
        """A pool dropped without close() does not keep its thread and workers until the process ends."""
        pool = workerpool.WorkerPool(2, context=multiprocessing.get_context("spawn"), initializer=_nothing)
        done = queue.SimpleQueue()
        pool.submit(_pid_after, 0.01, 0, done)
        pid = self._take(done, 1)[0]
        inner = pool._pool
        self.addCleanup(inner.close)                    # only if the test fails: the pool is closed already
        del pool
        gc.collect()
        start = time.monotonic()
        while (_alive(pid) or inner._thread.is_alive()) and time.monotonic() < start + 10:
            time.sleep(0.05)
        self.assertFalse(_alive(pid), "the worker of a dropped pool is still alive")
        self.assertFalse(inner._thread.is_alive())

    def test_a_pool_collected_in_its_own_thread(self):
        """The cyclic GC can collect a dropped pool in the pool's own thread while the thread holds the pool's lock:
        the pool is still closed, and nothing deadlocks (the GC too stayed stuck, for the whole process)."""
        proc = subprocess.run([sys.executable, "-c", _POOL_GC_IN_ITS_THREAD, os.path.dirname(__file__)],
                              capture_output=True, text=True, timeout=50)
        self.assertEqual(proc.stdout.split(), ["collected", "closed", "gc", "works"], proc.stderr)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_forked_child_leaves_a_dropped_pool_alone(self):
        """A process forked while a dropped pool waits for the GC does not close the parent's pool."""
        proc = subprocess.run([sys.executable, "-c", _POOL_FORKED_CHILD, os.path.dirname(__file__)],
                              capture_output=True, text=True, timeout=50)
        self.assertEqual(proc.stdout.split(), ["child", "done", "worker", "alive", "answer", "4"], proc.stderr)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_task_sent_to_a_killed_worker_whose_pipe_is_held_elsewhere(self):
        """A task larger than the pipe, sent to a worker killed since: the pipe does not end, and the send noticed
        nothing; the pool's thread waited for ever, and close() with it."""
        context = _ForkWhileStarting()
        self.addCleanup(lambda: [(other.kill(), other.join()) for other in context.others])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
            pool = workerpool.WorkerPool(1, context=context, initializer=_nothing)
            self.addCleanup(pool.close)
            done = queue.SimpleQueue()
            pool.submit(_echo, 1, "ready", done)
            self.assertEqual(self._take(done, 1), {"ready": 1})
            pool.submit(_die, 0, "die", done)
            time.sleep(0.3)                                 # it has died, which the pool does not know yet
            pool.submit(_echo, b"x" * BIG, "big", done)
            tag, ok, value = done.get(timeout=15)
            self.assertIsNone(ok)
            self.assertRegex(str(value), "killed by SIGKILL without returning its task")
            start = time.monotonic()
            pool.close()
            self.assertLess(time.monotonic() - start, 5)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_a_killed_worker_whose_pipe_is_held_elsewhere_is_found_while_others_answer(self):
        """The check of exit codes does not wait for a second in which no worker answers."""
        context = _ForkWhileStarting()
        self.addCleanup(lambda: [(other.kill(), other.join()) for other in context.others])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
            pool = workerpool.WorkerPool(2, context=context, initializer=_nothing)
            self.addCleanup(pool.close)
            done = queue.SimpleQueue()
            for k in range(2):
                pool.submit(_sleep, 0.5, k, done)
            self._take(done, 2)
            self.assertEqual(pool.processes, 2)
            held = next(iter(pool._pool._processes.values()))      # its pipe is the one held elsewhere
            os.kill(held.pid, signal.SIGKILL)
            start = time.monotonic()
            for k in range(400):                            # 8 s of answers from the other worker
                pool.submit(_sleep, 0.02, k, done)
            while True:
                tag, ok, value = done.get(timeout=30)
                if ok is None:
                    break
        self.assertLess(time.monotonic() - start, 5)
        self.assertRegex(str(value), "killed by SIGKILL without returning its task")

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_reaped_elsewhere(self):
        """With SIGCHLD ignored (spawn and fork workers): answers, a killed worker's error, and close()."""
        for method in METHODS:
            with self.subTest(start_method=method):
                proc = subprocess.run([sys.executable, "-c", _POOL_SIGCHLD_IGNORED, os.path.dirname(__file__), method],
                                      capture_output=True, text=True, timeout=50)
                self.assertEqual(proc.stdout.split(), ["results", "WorkerPoolError", "closed"], proc.stderr)

    def test_the_workers_end_with_a_killed_parent(self):
        """An idle worker at once; a busy one when its task ends, not after the next task it holds."""
        proc = subprocess.Popen([sys.executable, "-c", _POOL_KILLED_PARENT, os.path.dirname(__file__)],
                                stdout=subprocess.PIPE, text=True, start_new_session=True)
        try:
            line = proc.stdout.readline()
        finally:
            proc.stdout.close()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        pids = [int(pid) for pid in line.split()]
        self.addCleanup(lambda: [os.kill(pid, signal.SIGKILL) for pid in pids if _alive(pid)])
        self.assertEqual(len(pids), 2, line)
        idle, busy = pids
        start = time.monotonic()
        while _alive(idle) and time.monotonic() < start + 10:
            time.sleep(0.02)
        self.assertLess(time.monotonic() - start, 1.5, "the idle worker waited")
        while _alive(busy) and time.monotonic() < start + 20:
            time.sleep(0.05)
        self.assertFalse(_alive(busy), "the busy worker outlived its parent")
        self.assertLess(time.monotonic() - start, 10, "the busy worker ran the task it held next")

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


# argv: the tests folder. The pool's lock runs the cyclic GC in the pool's thread once the pool is dropped in a cycle.
_POOL_GC_IN_ITS_THREAD = """
import gc, multiprocessing, queue, sys, threading, time, weakref
sys.path.insert(0, sys.argv[1])
from test_workerpool import _alive, _echo, _nothing
from foldmatch.search import workerpool

class CollectingLock:
    def __init__(self):
        self.lock, self.armed = threading.Lock(), False
    def __enter__(self):
        self.lock.acquire()
        if self.armed and threading.current_thread().name == "foldmatch-workerpool":
            self.armed = False
            gc.collect()
            print("collected", flush=True)
    def __exit__(self, *_):
        self.lock.release()

if __name__ == "__main__":
    gc.disable()
    pool = workerpool.WorkerPool(2, context=multiprocessing.get_context("spawn"), initializer=_nothing)
    inner = pool._pool
    inner._lock = lock = CollectingLock()
    done = queue.SimpleQueue()
    for k in range(2):
        pool.submit(_echo, k, k, done)
    for _ in range(2):
        done.get()
    pids = [p.pid for p in inner._processes.values()]
    cycle = [pool]
    cycle.append(cycle)
    del pool, cycle
    lock.armed = True
    inner._wake_w.send_bytes(b"")                       # the thread takes the lock
    start = time.monotonic()
    while (inner._thread.is_alive() or any(map(_alive, pids))) and time.monotonic() < start + 20:
        time.sleep(0.05)
    if not inner._thread.is_alive() and not any(map(_alive, pids)):
        print("closed")
    class Cycle:
        pass
    c = Cycle()
    c.self = c
    ref = weakref.ref(c)
    del c
    gc.collect()
    if ref() is None:
        print("gc works")
"""


# argv: the tests folder. A child forked while a dropped pool waits for the GC runs the GC.
_POOL_FORKED_CHILD = """
import gc, multiprocessing, os, queue, sys, warnings
sys.path.insert(0, sys.argv[1])
from test_workerpool import _alive, _nothing
from foldmatch.search import workerpool

if __name__ == "__main__":
    warnings.simplefilter("ignore", DeprecationWarning)
    gc.disable()
    pool = workerpool.WorkerPool(1, context=multiprocessing.get_context("spawn"), initializer=_nothing)
    inner = pool._pool
    done = queue.SimpleQueue()
    pool.submit(len, b"abc", 0, done)
    done.get()
    worker = next(iter(inner._processes.values()))
    cycle = [pool]
    cycle.append(cycle)
    del pool, cycle
    pid = os.fork()
    if pid == 0:
        gc.collect()
        os._exit(0)
    os.waitpid(pid, 0)
    print("child done")
    if _alive(worker.pid):
        print("worker alive")
    inner.submit(len, b"abcd", 1, done)
    tag, ok, value = done.get(timeout=20)
    print("answer", workerpool.answer(value) if ok else value)
    inner.close()
"""


# argv: the tests folder, the start method.
_POOL_SIGCHLD_IGNORED = """
import multiprocessing, queue, signal, sys
sys.path.insert(0, sys.argv[1])
from test_workerpool import _echo, _killed, _nothing
from foldmatch.search import workerpool

signal.signal(signal.SIGCHLD, signal.SIG_IGN)
pool = workerpool.WorkerPool(3, context=multiprocessing.get_context(sys.argv[2]), initializer=_nothing)
done = queue.SimpleQueue()
for k in range(8):
    pool.submit(_echo, k, k, done)
if sorted(workerpool.answer(done.get()[2]) for _ in range(8)) == list(range(8)):
    print("results")
for k in range(8):
    pool.submit(_killed, k, k, done)
while True:
    tag, ok, value = done.get()
    if ok is None:
        print(type(value).__name__)
        break
pool.close()
print("closed")
"""


# argv: the tests folder. Prints the pid of an idle worker and of one that runs a 3 s task and holds a 30 s one, then
# is killed.
_POOL_KILLED_PARENT = """
import multiprocessing, os, queue, sys, time
sys.path.insert(0, sys.argv[1])
from test_workerpool import _echo, _nothing, _sleep
from foldmatch.search import workerpool

if __name__ == "__main__":
    pools, done = [], queue.SimpleQueue()
    for _ in range(2):
        pool = workerpool.WorkerPool(1, context=multiprocessing.get_context("spawn"), initializer=_nothing)
        pool.submit(_echo, 1, 1, done)
        done.get()
        pools.append(pool)
    pools[1].submit(_sleep, 3, "busy", done)
    pools[1].submit(_sleep, 30, "next", done)
    time.sleep(0.5)
    print(*[next(iter(pool._pool._processes.values())).pid for pool in pools], flush=True)
    os.kill(os.getpid(), 9)
"""


if __name__ == "__main__":
    unittest.main()
