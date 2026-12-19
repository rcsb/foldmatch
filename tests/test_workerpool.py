"""The pool of the BLOSUM62 Stage 2 (foldmatch.search.workerpool): it returns every result or raises, and leaves no
process behind. Its use by align_candidates is tested in test_alignment.py."""
import contextlib
import errno
import gc
import mmap
import multiprocessing
import multiprocessing.pool
import multiprocessing.popen_fork
import os
import queue
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
import warnings
import weakref
from unittest import mock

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
    return _stalled_while_answering(task)


def _stalled_while_answering(_):
    """Its length and 1000 bytes of its answer are written, the rest only after a minute."""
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


@contextlib.contextmanager
def _deadline(seconds: float):
    """TimeoutError (an OSError) in this (the main) thread after ``seconds``."""
    def expired(*_):
        raise TimeoutError(f"still waiting after {seconds} s")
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


def _answer_then_die(task):
    """Its answer is written whole, then its worker is killed at once."""
    send = multiprocessing.connection.Connection.send

    def send_then_die(self, obj):
        send(self, obj)
        os.kill(os.getpid(), signal.SIGKILL)
    multiprocessing.connection.Connection.send = send_then_die
    return task


def _pool_left_open():
    """The target of a process that never closes its pool."""
    global _LEFT_OPEN
    _LEFT_OPEN = workerpool.WorkerPool(4, context=multiprocessing.get_context("spawn"), initializer=_nothing)
    done = queue.SimpleQueue()
    for k in range(16):
        _LEFT_OPEN.submit(_sleep, 0.01, k, done)
    for _ in range(16):
        done.get()


class _InterruptedStart:
    """The start method's context, in which a signal handler runs (``interrupt``: it raises TimeoutError) as soon as
    the second worker has started, before its start returns."""

    def __init__(self, method):
        self.context = multiprocessing.get_context(method)
        self.started = []

    def __getattr__(self, name):
        return getattr(self.context, name)

    def Process(self, *args, **kwargs):
        process = self.context.Process(*args, **kwargs)
        start = process.start

        def interrupted():
            del process.start                             # spawn pickles the process
            start()
            self.started.append(process.pid)
            if len(self.started) == 2:
                self.interrupt()
        process.start = interrupted
        return process

    def interrupt(self):
        raise TimeoutError("the caller's")


def _open_files() -> int:
    return len(os.listdir("/dev/fd"))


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
    def test_a_worker_killed_in_its_answer_whose_pipe_is_held_elsewhere_is_an_error(self):
        """The rest of the answer never comes and the pipe does not end; before, the run waited for the other
        process."""
        context = _ForkWhileStarting()
        try:
            start = time.monotonic()
            with self.assertRaisesRegex(WorkerPoolError, "killed by SIGKILL without returning its task"):
                run_tasks(_killed_while_answering, range(8), workers=1, context=context, initializer=_nothing)
            self.assertLess(time.monotonic() - start, 10)
        finally:
            for other in context.others:
                other.kill()
                other.join()

    def test_messages_of_every_size(self):
        """Around the sizes at which a message is written or read in another way."""
        sizes = [0, 1, 16383, 16384, 16385, 65400, 65535, 65536, 65537, 1 << 20]
        self.assertEqual(self._run(_echo, [bytes([7]) * n for n in sizes], workers=1), [b"\7" * n for n in sizes])

    def test_the_callers_own_exception_is_not_a_lost_worker(self):
        """A signal handler that raises TimeoutError (an OSError, as a lost worker's pipe raises): in the middle of an
        answer it was reported as a killed worker, and while a worker started it was only logged."""
        for method in METHODS:
            with self.subTest(start_method=method, during="an answer"):
                with self.assertRaisesRegex(TimeoutError, "still waiting after 2 s"), _deadline(2):
                    self._run(_stalled_while_answering, [0], method=method)
                self.assertEqual(multiprocessing.active_children(), [])
            with self.subTest(start_method=method, during="a start"):
                context = _InterruptedStart(method)
                with self.assertRaisesRegex(TimeoutError, "the caller's"):
                    run_tasks(_echo, range(8), workers=3, context=context, initializer=_nothing)
                self.assertEqual([pid for pid in context.started if _alive(pid)], [])

    def test_an_exception_while_the_workers_are_stopped(self):
        """A signal handler that raises once the run stops its workers: all are stopped before it goes on."""
        for step in ("kill", "wait"):
            for method in METHODS:
                with self.subTest(step=step, start_method=method):
                    self._run(_echo, range(8), method=method)
                    before, real, calls = _open_files(), getattr(workerpool._Worker, step), []

                    def interrupted(worker, *args):
                        calls.append(worker.pid)
                        if len(calls) == 1:
                            raise TimeoutError("the caller's")
                        return real(worker, *args)
                    with mock.patch.object(workerpool._Worker, step, interrupted), \
                            self.assertRaisesRegex(TimeoutError, "the caller's"):
                        self._run(_echo, range(8), method=method)
                    self.assertEqual([pid for pid in calls if _alive(pid)], [])
                    self.assertEqual(_open_files(), before)

    def test_an_exception_while_multiprocessing_starts_a_worker(self):
        """Raised once the process runs, but before multiprocessing has noted it: only its frames know the process."""
        finalize, calls = multiprocessing.popen_fork.util.Finalize, []

        def interrupted(popen, *args, **kwargs):
            if isinstance(popen, multiprocessing.popen_fork.Popen):
                calls.append(popen.pid)
                if len(calls) == 2:
                    raise TimeoutError("the caller's")
            return finalize(popen, *args, **kwargs)
        for method in METHODS:
            with self.subTest(start_method=method):
                calls.clear()
                with mock.patch.object(multiprocessing.popen_fork.util, "Finalize", interrupted), \
                        self.assertRaisesRegex(TimeoutError, "the caller's"):
                    self._run(_echo, range(8), method=method)
                self.assertEqual([pid for pid in calls if _alive(pid)], [])        # nor a zombie

    def test_a_spawned_process_whose_id_is_not_known_ends(self):
        """Raised (Ctrl-C) once the process runs, but before multiprocessing has its id. It waited for the end of its
        pipe, which came only once the exception was gone, and the process that started it could not end before."""
        spawnv, pids = multiprocessing.util.spawnv_passfds, []

        def interrupted(path, args, fds):
            pid = spawnv(path, args, fds)
            if any("spawn_main" in str(arg) for arg in args):                  # not the resource tracker
                pids.append(pid)
                if len(pids) == 2:
                    raise KeyboardInterrupt
            return pid
        with mock.patch.object(multiprocessing.util, "spawnv_passfds", interrupted):
            try:
                self._run(_echo, range(8), method="spawn")
            except KeyboardInterrupt as exc:
                held = exc
        self.assertIsNotNone(held.__traceback__)
        os.waitpid(pids[1], 0)                             # until the deadline, if the process does not end

    def test_an_exception_is_freed_with_its_last_reference(self):
        """Not only by the cyclic GC: it holds what the interrupted call held."""
        class Interrupted(Exception):
            pass

        def fail(*_):
            raise Interrupted
        gc.disable()
        self.addCleanup(gc.enable)
        for method in METHODS:
            for target, name in ((multiprocessing.popen_fork.Popen, "__init__"), (workerpool._Worker, "kill"),
                                 (multiprocessing.popen_fork.util, "Finalize")):
                with self.subTest(start_method=method, during=name):
                    real = getattr(target, name)
                    ref, calls = None, []

                    def once(*args, **kwargs):
                        calls.append(1)
                        if len(calls) == 1:
                            fail()
                        return real(*args, **kwargs)
                    try:
                        with mock.patch.object(target, name, once):
                            self._run(_echo, range(4), workers=2, method=method)
                    except Interrupted as exc:
                        ref = weakref.ref(exc)
                    self.assertIsNotNone(ref)
                    self.assertIsNone(ref())

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_one_exception_raised_twice(self):
        """A handler can raise one object again: its traceback still shows the earlier start, whose files are closed,
        and their numbers are the caller's by then."""
        error = TimeoutError("the caller's")
        with mock.patch.object(os, "fork", side_effect=error):
            try:                                           # not assertRaises, which clears the traceback's frames
                self._run(_echo, range(8), method="fork")
            except TimeoutError as exc:
                self.assertIs(exc, error)
        files = [fd for _ in range(8) for fd in os.pipe()]
        self.addCleanup(lambda: [os.close(fd) for fd in files])
        with mock.patch.object(multiprocessing.context.ForkProcess, "start", side_effect=error), \
                self.assertRaises(TimeoutError):
            self._run(_echo, range(8), method="fork")
        for fd in files:
            os.fstat(fd)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_without_room_for_a_thread(self):
        """Linux counts threads as processes: a worker that cannot start the thread that watches its parent does
        without, as a run does with fewer workers."""
        parent, start = os.getpid(), threading.Thread.start

        def limited(thread):
            if os.getpid() != parent:
                raise RuntimeError("can't start new thread")
            start(thread)
        with mock.patch.object(threading.Thread, "start", limited):
            self.assertEqual(sorted(self._run(_echo, range(8), method="fork")), list(range(8)))

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_the_answer_of_a_worker_killed_since_counts(self):
        """Also when its pipe, held elsewhere, does not end."""
        context = _ForkWhileStarting()
        try:
            for answer in (1, b"x" * BIG):
                self.assertEqual(run_tasks(_answer_then_die, [answer], workers=1, context=context,
                                           initializer=_nothing), [answer])
        finally:
            for other in context.others:
                other.kill()
                other.join()

    def test_an_answer_of_more_than_2_gib(self):
        """macOS refuses to read 2 GiB or more at once. (Only the first bytes are sent, then the pipe ends; the buffer
        is never touched beyond them.)"""
        ours, theirs = multiprocessing.Pipe()
        with ours, theirs, mock.patch.object(workerpool, "bytearray", lambda n: mmap.mmap(-1, n), create=True):
            theirs._send(struct.pack("!i", -1) + struct.pack("!Q", (1 << 31) + (1 << 20)) + b"x" * 1000)
            theirs.close()
            with self.assertRaises(EOFError):
                workerpool._recv(mock.Mock(conn=ours))

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_reaped_elsewhere(self):
        """With SIGCHLD ignored the workers' exit codes are unknown: a run still returns its results, and a killed
        worker still raises WorkerPoolError, also when its pipe is held elsewhere. Process.close() refused such
        workers and failed the run."""
        proc = subprocess.run([sys.executable, "-c", _SIGCHLD_IGNORED, os.path.dirname(__file__)],
                              capture_output=True, text=True, timeout=50)
        self.assertEqual(proc.stdout.split(),
                         ["results", "WorkerPoolError", "WorkerPoolError", "children", "0", "files", "0"], proc.stderr)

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
        self._run(_echo, range(8))
        before = _open_files()
        for _ in range(3):
            self._run(_echo, range(8))
            with self.assertRaises(WorkerPoolError):
                self._run(_killed, range(8))
        self.assertLessEqual(_open_files(), before)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_too_few_open_files_for_every_worker(self):
        import resource
        self._run(_echo, range(8), method="fork")
        before = _open_files()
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
                # multiprocessing leaves the first pipe of a start open when it cannot open the second
                self.assertEqual(_open_files(), before)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_too_many_processes_for_every_worker(self):
        """A fork that fails (the limit of processes): the run goes on, and multiprocessing's pipes are closed."""
        self._run(_echo, range(8), method="fork")
        before = _open_files()
        fork, calls = os.fork, []

        def limited():
            calls.append(1)
            if len(calls) > 2:
                raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
            return fork()
        with mock.patch.object(os, "fork", limited), self.assertLogs(workerpool.logger, "WARNING") as logs:
            self.assertEqual(sorted(self._run(_echo, range(20), workers=4, method="fork")), list(range(20)))
        self.assertRegex(logs.output[0], "going on with 2 workers")
        self.assertEqual(_open_files(), before)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_the_workers_of_two_runs_end_with_a_killed_parent(self):
        """Two threads' runs at once: the second's workers hold the first's pipes, which do not end with the parent.
        All were still there until the tasks ended."""
        self._end_with_the_parent("fork", "2", 6)

    def test_the_workers_end_with_a_killed_parent(self):
        """The workers of a killed process (a service that aligns, say) do not stay behind, idle or in a task."""
        for method in multiprocessing.get_all_start_methods():
            with self.subTest(start_method=method):
                self._end_with_the_parent(method, "1", 3)

    def _end_with_the_parent(self, method, runs, workers):
        proc = subprocess.Popen([sys.executable, "-c", _KILLED_PARENT, os.path.dirname(__file__), method, runs],
                                stdout=subprocess.PIPE, text=True)
        with proc.stdout:
            pids = [int(pid) for pid in proc.stdout.readline().split()]
        self.addCleanup(lambda: [os.kill(pid, signal.SIGKILL) for pid in pids if _alive(pid)])
        proc.wait()
        self.assertEqual(len(pids), workers)
        start = time.monotonic()
        while any(map(_alive, pids)) and time.monotonic() < start + 10:        # the tasks take 30 s
            time.sleep(0.05)
        self.assertEqual([pid for pid in pids if _alive(pid)], [], "workers outlived their parent")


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

    def test_every_close_waits_for_the_workers(self):
        """The second of two threads that close the pool returned while the first still waited. Both go on at the same
        moment, and the pool's own pipe is closed once (twice could close a file opened since)."""
        pool = self._pool(2)
        done = queue.SimpleQueue()
        for k in range(2):
            pool.submit(_pid_after, 0.3, k, done)
        pids = self._take(done, 2).values()
        inner, release = pool._pool, workerpool._Worker.release
        closing = threading.Event()

        def slow(worker):
            closing.set()
            time.sleep(0.5)
            release(worker)
        wake, closed = inner._wake_w, []
        close = wake._close

        def close_slowly():
            closed.append(1)
            time.sleep(0.5)
            close()
        with mock.patch.object(workerpool._Worker, "release", slow), mock.patch.object(wake, "_close", close_slowly):
            first = threading.Thread(target=inner.close)
            first.start()
            closing.wait()
            inner.close()
            self.assertFalse(inner._thread.is_alive())
            self.assertEqual([pid for pid in pids if _alive(pid)], [])
            first.join()
        self.assertEqual(closed, [1])

    def test_close_in_the_middle_of_submit(self):
        """A signal handler (or the cyclic GC) closes the pool in the thread that is in submit(), which holds the
        pool's lock: close() waited for itself."""
        context = _InterruptedStart("spawn")
        pool = workerpool.WorkerPool(2, context=context, initializer=_nothing)
        self.addCleanup(pool.close)
        context.interrupt = pool.close
        done = queue.SimpleQueue()
        with _deadline(20):
            for k in range(2):
                pool.submit(_sleep, 30, k, done)
            tag, ok, value = done.get()
            self.assertIsNone(ok)
            self.assertRegex(str(value), "closed before this task was answered")
            pool.close()
        self.assertEqual([pid for pid in context.started if _alive(pid)], [])

    def test_close_in_the_middle_of_close(self):
        """A signal handler closes the pool while the same thread waits in close(): joining a thread inside a join of
        it can wait for itself, as both take the same lock."""
        pool = self._pool(1)
        thread = pool._pool._thread
        join, joins = thread.join, []

        def interrupted(*args):
            joins.append(1)
            if len(joins) == 1:
                pool.close()                               # the handler's
            join(*args)
        with mock.patch.object(thread, "join", interrupted):
            pool.close()
        self.assertEqual(joins, [1])
        self.assertFalse(thread.is_alive())

    def test_an_exception_while_the_pool_is_woken(self):
        """A signal handler that raises in submit(), before the pool's thread is told of the task: the thread was not
        told of any later task either, and found them only at its check for lost workers."""
        with mock.patch.object(workerpool, "_CHECK_SECONDS", 60):
            pool = self._pool(1)
            done = queue.SimpleQueue()
            pool.submit(_echo, 0, 0, done)
            self._take(done, 1)
            with mock.patch.object(pool._pool._wake_w, "send_bytes", side_effect=TimeoutError("the caller's")), \
                    self.assertRaises(TimeoutError):
                pool.submit(_echo, 1, 1, queue.SimpleQueue())
            pool.submit(_echo, 2, 2, done)
            self.assertEqual(workerpool.answer(done.get(timeout=20)[2]), 2)

    @unittest.skipUnless(os.name == "posix", "pairs of sockets")
    def test_a_pipe_holds_more_than_the_system_gives_it(self):
        """8 KiB on macOS, where large tasks and answers took three times as long."""
        pool = self._pool(1)
        done = queue.SimpleQueue()
        pool.submit(_echo, 0, 0, done)
        self._take(done, 1)
        (conn,) = pool._pool._processes
        with socket.socket(fileno=os.dup(conn.fileno())) as end:
            for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                self.assertGreaterEqual(end.getsockopt(socket.SOL_SOCKET, option), workerpool._PIPE_BYTES)

    @unittest.skipUnless(os.name == "posix", "pairs of sockets")
    def test_a_pipe_that_cannot_hold_more(self):
        """The system's refusal is no error of the run; a signal handler's exception is the caller's. No file stays
        open either way."""
        ours, theirs = multiprocessing.Pipe()
        self.addCleanup(ours.close)
        self.addCleanup(theirs.close)
        files = _open_files()
        for method in ("setsockopt", "__init__"):
            for error in (OSError(errno.ENOBUFS, "no buffers"), TimeoutError("the caller's")):
                with self.subTest(during=method, error=error):
                    refuses = type("Refuses", (socket.socket,), {method: mock.Mock(side_effect=error)})
                    expected = (self.assertRaisesRegex(TimeoutError, "the caller's")
                                if isinstance(error, TimeoutError) else contextlib.nullcontext())
                    with mock.patch.object(workerpool.socket, "socket", refuses), expected:
                        workerpool._widen(ours)
                    self.assertEqual(_open_files(), files)
        ours.send(1)
        self.assertEqual(theirs.recv(), 1)

    def test_a_default_timeout_of_the_callers_sockets(self):
        """socket.setdefaulttimeout() made the workers' ends non-blocking: no worker could wait for a task."""
        self.addCleanup(socket.setdefaulttimeout, socket.getdefaulttimeout())
        socket.setdefaulttimeout(30)
        for method in METHODS:
            with self.subTest(start_method=method):
                self.assertEqual(sorted(run_tasks(_echo, range(4), workers=2, initializer=_nothing,
                                                  context=multiprocessing.get_context(method))), [0, 1, 2, 3])
        done = queue.SimpleQueue()
        self._pool(1).submit(_echo, 1, 1, done)
        self.assertEqual(self._take(done, 1), {1: 1})

    def test_no_task_waits_behind_a_long_one(self):
        """A warm pool handed each worker its next task in advance, also behind the longest one of a new batch, where
        it waited while the other worker had nothing to do."""
        pool = self._pool(2)
        done = queue.SimpleQueue()
        for k in range(20):                                # quick tasks: both workers get the next one in advance
            pool.submit(_pid_after, 0.001, k, done)
        self._take(done, 20)
        time.sleep(0.3)                                    # the pool's thread has seen that there is nothing more
        for k, seconds in enumerate((3, 0.2, 0.2, 0.2)):
            pool.submit(_pid_after, seconds, k, done)
        got = [next(iter(self._take(done, 1).items())) for _ in range(4)]
        self.assertEqual([k for k, _ in got], [1, 2, 3, 0])
        self.assertEqual(len({pid for _, pid in got[:3]}), 1)

    def test_cancel_needs_no_lock(self):
        """The cyclic GC can cancel (a suspended CodeAlignmentPool.run generator it closes) in the thread that holds
        the pool's lock."""
        pool = self._pool(1)
        done = queue.SimpleQueue()
        with _deadline(10):
            with pool._pool._lock:
                pool.cancel(done)
        pool.submit(_echo, 1, 1, done)                     # tasks submitted since are not dropped
        self.assertEqual(self._take(done, 1), {1: 1})

    def test_a_process_that_leaves_its_pool_open_ends_well(self):
        """The pool is closed before multiprocessing's clean-up at exit: each got in the other's way, and the process
        ended with exit code 1 about every other time, or not at all."""
        context = multiprocessing.get_context("spawn")
        processes = [context.Process(target=_pool_left_open) for _ in range(12)]
        for k in range(0, 12, 4):
            for process in processes[k:k + 4]:
                process.start()
            for process in processes[k:k + 4]:
                process.join(40)
        self.assertEqual([process.exitcode for process in processes], [0] * 12)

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
    def test_a_worker_killed_in_its_answer_whose_pipe_is_held_elsewhere_is_an_error(self):
        context = _ForkWhileStarting()
        self.addCleanup(lambda: [(other.kill(), other.join()) for other in context.others])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
            pool = workerpool.WorkerPool(1, context=context, initializer=_nothing)
            self.addCleanup(pool.close)
            done = queue.SimpleQueue()
            pool.submit(_killed_while_answering, 3, 3, done)
            tag, ok, value = done.get(timeout=15)
        self.assertIsNone(ok)
        self.assertRegex(str(value), "killed by SIGKILL without returning its task")

    def test_the_callers_own_exception_while_a_worker_starts(self):
        """As in run_tasks: it reaches the caller of submit, its worker does not stay, and the pool goes on."""
        context = _InterruptedStart("spawn")
        pool = workerpool.WorkerPool(3, context=context, initializer=_nothing)
        self.addCleanup(pool.close)
        done = queue.SimpleQueue()
        pool.submit(_sleep, 0.5, 0, done)
        with self.assertRaisesRegex(TimeoutError, "the caller's"):
            pool.submit(_echo, 1, 1, done)
        self.assertFalse(_alive(context.started[1]))
        pool.submit(_echo, 2, 2, done)
        self.assertEqual(self._take(done, 3), {0: 0.5, 1: 1, 2: 2})

    def test_a_worker_that_has_ended_is_never_signalled(self):
        """With SIGCHLD ignored the process id of a worker that has ended is free, and can be anyone's by the time the
        stopped pool is closed, or the process ends."""
        proc = subprocess.run([sys.executable, "-c", _POOL_NEVER_SIGNALLED, os.path.dirname(__file__)],
                              capture_output=True, text=True, timeout=50)
        self.assertEqual(proc.stdout.split(), ["stopped", "signals", "0"], proc.stderr)

    @unittest.skipUnless("fork" in METHODS, "needs fork")
    def test_workers_reaped_elsewhere(self):
        """With SIGCHLD ignored (spawn and fork workers): answers, a killed worker's error, and close()."""
        for method in METHODS:
            with self.subTest(start_method=method):
                proc = subprocess.run([sys.executable, "-c", _POOL_SIGCHLD_IGNORED, os.path.dirname(__file__), method],
                                      capture_output=True, text=True, timeout=50)
                self.assertEqual(proc.stdout.split(), ["results", "WorkerPoolError", "closed"], proc.stderr)

    def test_the_workers_end_with_a_killed_parent(self):
        """An idle worker at once; a busy one within about a second, whatever its task."""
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
        while _alive(busy) and time.monotonic() < start + 10:
            time.sleep(0.05)
        self.assertFalse(_alive(busy), "the busy worker outlived its parent")

    def test_a_worker_that_cannot_start_is_an_error(self):
        pool = self._pool(initializer=_exit_7)
        done = queue.SimpleQueue()
        pool.submit(_echo, 1, 1, done)
        tag, ok, value = done.get()
        self.assertIsNone(ok)
        self.assertRegex(str(value), "exit code 7 before it was ready")


# argv: the tests folder, the start method, the runs. Killed once each run has had two workers in a 30 s task, and one
# idle, for at least a second.
_KILLED_PARENT = """
import multiprocessing, os, sys, threading, time
sys.path.insert(0, sys.argv[1])
from test_workerpool import _nothing, _sleep
from foldmatch.search.workerpool import run_tasks

def run():
    run_tasks(_sleep, [30, 30, 0.01], workers=3, context=multiprocessing.get_context(sys.argv[2]), initializer=_nothing)

for _ in range(int(sys.argv[3])):
    threading.Thread(target=run, daemon=True).start()
    time.sleep(3)
print(*[p.pid for p in multiprocessing.active_children()], flush=True)
os.kill(os.getpid(), 9)
"""


# argv: the tests folder. Prints at the end how many workers multiprocessing still takes for running (it would signal
# their process ids at exit, whosever they are by then), and how many files they left open.
_SIGCHLD_IGNORED = """
import multiprocessing, signal, sys
sys.path.insert(0, sys.argv[1])
from test_workerpool import _ForkWhileStarting, _echo, _killed, _nothing, _open_files
from foldmatch.search.workerpool import WorkerPoolError, run_tasks

signal.signal(signal.SIGCHLD, signal.SIG_IGN)
context = multiprocessing.get_context("fork")
before = _open_files()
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
left = [p for p in multiprocessing.active_children() if p is not held.others[0]]
print("children", len(left), "files", _open_files() - before - 2)    # the held process has two of its own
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
        self.lock, self.armed = threading.RLock(), False
        self._is_owned = self.lock._is_owned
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


# argv: the tests folder. One of three idle workers is killed; from then on the signals sent to workers that have
# ended are counted, also in close() and in multiprocessing's clean-up at exit (signal 0 is only a look).
_POOL_NEVER_SIGNALLED = """
import multiprocessing, multiprocessing.util, os, queue, signal, sys, time
sys.path.insert(0, sys.argv[1])
from test_workerpool import _alive, _nothing, _sleep
from foldmatch.search import workerpool

if __name__ == "__main__":
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    pool = workerpool.WorkerPool(3, context=multiprocessing.get_context("spawn"), initializer=_nothing)
    done = queue.SimpleQueue()
    for k in range(3):
        pool.submit(_sleep, 0.5, k, done)
    for _ in range(3):
        done.get()
    pids = [worker.pid for worker in pool._pool._processes.values()]
    kill, signals = os.kill, []

    def counted(pid, sig):
        kill(pid, 0)                                      # ProcessLookupError once it has ended, as for anyone
        kill(pid, sig)

    def watched(pid, sig):
        try:
            counted(pid, sig)
        except ProcessLookupError:
            if sig:
                signals.append((pid, sig))
            raise
    os.kill = watched
    kill(pids[0], signal.SIGKILL)
    pool._pool._thread.join(20)
    while any(map(_alive, pids)):
        time.sleep(0.01)
    print("stopped")
    pool.close()
    multiprocessing.util._exit_function()
    print("signals", len(signals))
    print(signals, file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
"""


# argv: the tests folder. Prints the pid of an idle worker and of one that runs a 30 s task and holds another, then is
# killed.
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
    pools[1].submit(_sleep, 30, "busy", done)
    pools[1].submit(_sleep, 30, "next", done)
    time.sleep(0.5)
    print(*[next(iter(pool._pool._processes.values())).pid for pool in pools], flush=True)
    os.kill(os.getpid(), 9)
"""


if __name__ == "__main__":
    unittest.main()
