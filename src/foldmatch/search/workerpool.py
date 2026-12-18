"""The process pools of the Stage 2s, which fail when a worker is lost: :func:`run_tasks`, one-shot (BLOSUM62), and
:class:`WorkerPool`, persistent (esm-codes, :class:`~foldmatch.search.code_alignment.CodeAlignmentPool`).

The standard pools can leave the parent waiting for ever for a task whose worker was killed (the out-of-memory
killer, say): ``multiprocessing.Pool`` starts another worker but not the task, and
``concurrent.futures.ProcessPoolExecutor``, which notices the death, still waits for the rest of a result whose
worker was killed while writing it (all workers share one result pipe, so it never ends). The executor's workers also
stay behind when the parent itself is killed.

Here every worker has a pipe of its own, whose other end only the parent holds, so a lost worker reads as the end of
its pipe, whatever it was doing, and a lost parent as the end of the worker's: an idle worker ends at once, a busy
one when its task ends. A process that another thread forks during a run holds these ends too. A worker lost between
two messages, or while a task is sent to it, is then noticed by its exit code, which is checked every
``_CHECK_SECONDS`` however busy the other workers are; but one lost in the middle of its answer still leaves the parent
waiting, and the workers of a lost parent wait for that process to end. In :func:`run_tasks` the calling thread does
all the work: there are no helper threads and no shared locks, so a process that forks workers stays as it was.
:class:`WorkerPool` has one thread of its own, which reads the answers as they come and hands out the next tasks, so
that its workers do not wait while the caller is busy; it is meant for spawn workers.

No call here waits in ``waitpid`` (as ``Process.join`` does): when SIGCHLD is ignored, macOS does not always wake it.
A worker reaped elsewhere (SIGCHLD ignored, a handler that calls ``waitpid``, another thread's multiprocessing
cleanup) has an exit code that is never known; it has ended when its process id is gone.
"""
import contextlib
import logging
import os
import pickle
import queue
import selectors
import signal
import struct
import threading
import time
import weakref
from collections import deque
from multiprocessing import connection
from multiprocessing.pool import ExceptionWithTraceback, MaybeEncodingError
from multiprocessing.reduction import ForkingPickler
from typing import Callable, Hashable, Iterable, List, Optional

logger = logging.getLogger(__name__)

#: Seconds between two checks of whether the waiting workers have ended (and of a worker whose pipe stays full while a
#: task is sent to it).
_CHECK_SECONDS = 1.0


class WorkerPoolError(RuntimeError):
    """A Stage-2 worker process ended without returning its task's result: it was killed (for example by the
    out-of-memory killer) or could not start (a script without an ``if __name__ == "__main__":`` guard). The pool
    is stopped; a persistent :class:`~foldmatch.search.code_alignment.CodeAlignmentPool` starts a new one at its next
    batch."""


def _work(conn, parent_ends, fn, initializer, initargs):
    """A worker: announce that it is ready, then answer every task with ``(True, result)`` or ``(False, error)``
    until the parent closes the pipe or ends."""
    # A forked worker has the parent's ends of its own pipe and of the earlier workers'. Held open here, they would
    # keep the workers from seeing the parent end.
    for end in parent_ends:
        end.close()
    initializer(*initargs)
    try:
        conn.send(None)
        while True:
            task = conn.recv()
            try:
                answer = (True, fn(task))
            except Exception as exc:  # noqa: BLE001  (raised by the parent)
                answer = (False, ExceptionWithTraceback(exc, exc.__traceback__))
            try:
                conn.send(answer)
            except OSError:
                raise
            except Exception as exc:  # noqa: BLE001  (not picklable, or no memory to pickle it; nothing was written)
                conn.send((False, MaybeEncodingError(exc, type(answer[1]).__name__)))
    except (EOFError, OSError):  # the parent has gone
        pass


def _pool_work(conn, parent_ends, initializer, initargs):
    """A worker of a :class:`WorkerPool`: as :func:`_work`, for tasks ``(function, argument)``, which a thread of its
    own reads as they come (the parent never waits to send one, and a worker holds the next task while it runs one).
    It ends when the parent closes the pipe or ends: at once when idle, else when its task ends. Unlike :func:`_work`
    (and ``multiprocessing.Pool``), it answers any exception a task raises, ``SystemExit`` and ``KeyboardInterrupt``
    too, as ``ProcessPoolExecutor`` does."""
    for end in parent_ends:
        end.close()
    initializer(*initargs)
    tasks: "queue.SimpleQueue" = queue.SimpleQueue()
    gone = threading.Event()

    failed = []                                           # what ended the reader, other than the parent's end

    def read():
        try:
            while True:
                tasks.put(conn.recv_bytes())
        except (EOFError, OSError):                       # the parent has gone
            pass
        except BaseException as exc:  # noqa: BLE001  (no memory for a task, say: the worker must end, not wait)
            failed.append(exc)
        finally:
            gone.set()
            try:
                tasks.put(None)
            except BaseException:  # noqa: BLE001
                os._exit(1)

    threading.Thread(target=read, name="foldmatch-worker-tasks", daemon=True).start()
    try:
        conn.send(None)
        while True:
            message = tasks.get()
            if message is None or gone.is_set():
                if failed:
                    raise failed[0]                       # the worker ends with exit code 1 and the traceback
                return
            try:
                fn, task = pickle.loads(message)
                answer = (True, fn(task))
            except BaseException as exc:  # noqa: BLE001  (raised by the parent; SystemExit too, as in the executor)
                answer = (False, ExceptionWithTraceback(exc, exc.__traceback__))
            try:
                conn.send(answer)
            except OSError:
                raise
            except Exception as exc:  # noqa: BLE001  (not picklable, or no memory to pickle it; nothing was written)
                conn.send((False, MaybeEncodingError(exc, type(answer[1]).__name__)))
    except (EOFError, OSError):  # the parent has gone
        pass


def _start(context, earlier, fn, initializer, initargs):
    """``(the parent's end of its pipe, the process)`` of a new worker; ``earlier``: the parent's ends so far. ``fn``
    None: a worker of a :class:`WorkerPool` (:func:`_pool_work`)."""
    ours, theirs = context.Pipe()
    try:
        inherited = [*earlier, ours] if context.get_start_method() == "fork" else []
        if fn is None:
            target, args = _pool_work, (theirs, inherited, initializer, initargs)
        else:
            target, args = _work, (theirs, inherited, fn, initializer, initargs)
        process = context.Process(target=target, args=args, daemon=True)
        process.start()
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()                                    # the worker's alone: its death ends the pipe
    return ours, process


def _ended(process) -> bool:
    """Whether a worker has ended, without waiting."""
    if process.exitcode is not None:
        return True
    if os.name != "posix":
        return False                                      # no SIGCHLD to reap it elsewhere; os.kill would signal it
    try:
        os.kill(process.pid, 0)
    except ProcessLookupError:
        return True                                       # reaped elsewhere
    return False


def _send(conn, payload, process) -> None:
    """``conn.send_bytes(payload)`` to a worker, which notices when the worker ends while its pipe is full.

    When another process holds the worker's end of its pipe as well, the pipe does not end with the worker, and a
    payload larger than what the pipe holds would wait for ever: here the pipe is written without waiting, and
    whether the worker has ended is checked every ``_CHECK_SECONDS`` while it stays full (``BrokenPipeError``, as for
    a pipe that ended). The bytes on the wire are those of ``send_bytes``."""
    if os.name != "posix":
        conn.send_bytes(payload)
        return
    n = len(payload)
    header = struct.pack("!i", n) if n <= 0x7fffffff else struct.pack("!i", -1) + struct.pack("!Q", n)
    fd = conn.fileno()
    selector = None
    os.set_blocking(fd, False)
    try:
        for part in (header, payload):
            view = memoryview(part).cast("B")
            while view:
                try:
                    view = view[os.write(fd, view):]
                except BlockingIOError:
                    if selector is None:
                        selector = selectors.PollSelector()  # needs no file of its own (DefaultSelector does)
                        selector.register(fd, selectors.EVENT_WRITE)
                    if not selector.select(_CHECK_SECONDS) and _ended(process):
                        raise BrokenPipeError(f"the worker {process.pid} ended while its pipe was full") from None
    finally:
        if selector is not None:
            selector.close()
        os.set_blocking(fd, True)


def _lost_ends(ends, answered, processes) -> list:
    """Those of ``ends`` (not ``answered``) whose worker has ended with nothing left to read in its pipe."""
    return [conn for conn in ends if conn not in answered and _ended(processes[conn]) and not conn.poll()]


def _wait_ended(process, timeout=None) -> bool:
    """Wait for a worker to end, for at most ``timeout`` seconds (``None``: for ever); whether it has."""
    deadline = None if timeout is None else time.monotonic() + timeout
    delay = 0.0005
    while not _ended(process):
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(delay)
        delay = min(2 * delay, 0.05)
    return True


#: What :func:`_lost` says after a worker that was ready was lost, about its memory.
FEWER_WORKERS = ("If it was killed by the out-of-memory killer, fewer workers (--align-workers, num_workers) need "
                 "less memory")


def _lost(process, ready: bool, stage: str = "Stage 2", memory: str = FEWER_WORKERS) -> WorkerPoolError:
    """The error for a worker that ended without answering: its pipe ended, or it has an exit code (``stage``
    starts the message; ``memory``: the advice after a worker that was ready)."""
    ended = _wait_ended(process, 1)
    code = process.exitcode
    if code is None:
        how = "ended" if ended else "closed its pipe"
    elif code < 0:
        try:
            how = f"was killed by {signal.Signals(-code).name}"
        except ValueError:
            how = f"was killed by signal {-code}"
    else:
        how = f"ended with exit code {code}"
    if ready:
        why = f"without returning its task. {memory}"
    else:
        why = ("before it was ready. It may have been killed by the out-of-memory killer, or, where workers are "
               "spawned (macOS, Windows), the script that runs this Stage 2 does not guard its entry point with "
               "'if __name__ == \"__main__\":'")
    return WorkerPoolError(f"{stage}: a worker process {how} {why}. The worker pool was stopped.")


def run_tasks(fn: Callable, tasks: Iterable, *, workers: int, context, initializer: Callable,
              initargs: tuple = ()) -> List:
    """``[fn(task) for task in tasks]`` on ``workers`` processes of the multiprocessing ``context``, the results in
    the order in which they complete.

    The tasks are started in the given order, each one when a worker is free for it, and pickled only then. The first
    task that raises ends the run with its exception, and a worker that ends without returning its task ends it with
    :class:`WorkerPoolError`. No worker is left when this returns or raises. ``initializer(*initargs)`` runs first in
    every worker; one that raises is a worker that could not start."""
    tasks = deque(tasks)
    missing = len(tasks)
    results: List = []
    processes = {}                                        # the parent's end of its pipe -> the worker
    ready = set()                                         # the ends whose worker has started
    try:
        for _ in range(min(workers, missing)):
            try:
                ours, process = _start(context, list(processes), fn, initializer, initargs)
            except OSError as exc:
                if not processes:
                    raise
                # A worker takes three open files here and two in a multiprocessing.Pool: with very many CPUs and a
                # low limit (ulimit -n), that must not fail a run that would have worked.
                logger.warning(f"Stage 2: going on with {len(processes)} workers; the next could not be started: {exc}")
                break
            processes[ours] = process
        waiting = set(processes)                          # the ends that will send something
        check = time.monotonic() + _CHECK_SECONDS
        while missing:
            answered = connection.wait(waiting, timeout=_CHECK_SECONDS)
            if time.monotonic() >= check:
                # A process that another thread forked while a worker was starting holds the worker's end of its pipe
                # as well, so that the pipe does not end with the worker. Whether it has ended tells instead, checked
                # every _CHECK_SECONDS however busy the other workers are.
                for conn in _lost_ends(waiting, answered, processes):
                    raise _lost(processes[conn], conn in ready)
                check = time.monotonic() + _CHECK_SECONDS
            for conn in answered:
                try:
                    message = conn.recv_bytes()
                    # The next task first: the worker need not wait while its result is unpickled.
                    if tasks:
                        _send(conn, ForkingPickler.dumps(tasks.popleft()), processes[conn])
                    else:
                        waiting.discard(conn)             # idle from here on: its end would lose nothing
                except (EOFError, OSError) as exc:
                    raise _lost(processes[conn], conn in ready) from exc
                if conn not in ready:
                    ready.add(conn)
                    continue
                ok, value = pickle.loads(message)
                if not ok:
                    raise value
                results.append(value)
                missing -= 1
        return results
    finally:
        # SIGKILL, not SIGTERM: forked workers have the parent's signal handlers, and one that ignores SIGTERM
        # (uvicorn's, say) would make the wait below last for ever. The workers hold nothing that needs cleaning up.
        for process in processes.values():
            process.kill()
        for conn, process in processes.items():
            conn.close()
            _wait_ended(process)
            # Reaped elsewhere, it has ended but its exit code is unknown, and close() refuses it. That must not fail
            # a run. Its Process stays among multiprocessing's children, with two open files, as in a
            # multiprocessing.Pool.
            with contextlib.suppress(ValueError):
                process.close()


class _Pool:
    """The pool behind a :class:`WorkerPool`, which its thread holds (but not the :class:`WorkerPool`)."""

    def __init__(self, size: int, *, context, initializer: Callable, initargs: tuple = (),
                 start_env: Callable = contextlib.nullcontext, stage: str = "Stage 2", memory: str = FEWER_WORKERS,
                 depth: int = 2):
        if size < 1:
            raise ValueError(f"a worker pool needs at least one worker, got {size}")
        self.size, self.depth = int(size), depth
        self._context, self._initializer, self._initargs, self._start_env = context, initializer, initargs, start_env
        self._stage, self._memory = stage, memory
        self._lock = threading.Lock()
        self._processes = {}                              # the parent's end of its pipe -> the worker, every one
        self._starting = set()                            # the ends whose worker is not ready yet
        self._busy = {}                                   # end of a ready worker -> deque of (done, tag) it holds
        self._queue: deque = deque()                      # (done, tag, fn, task) not sent yet
        self._error: Optional[WorkerPoolError] = None
        self._closed = False
        self._abandoned = False                           # its WorkerPool was dropped: the thread closes it
        self._pid = os.getpid()
        self._wake_r, self._wake_w = connection.Pipe(duplex=False)
        self._woken = False
        self._thread = threading.Thread(target=self._dispatch, name="foldmatch-workerpool", daemon=True)
        self._thread.start()

    @property
    def processes(self) -> int:
        return len(self._processes)

    def submit(self, fn: Callable, task, tag: Hashable, done: "queue.SimpleQueue") -> None:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("the worker pool is closed")
            self._queue.append((done, tag, fn, task))
            idle = sum(not held for held in self._busy.values())
            if len(self._queue) > idle + len(self._starting) and len(self._processes) < self.size:
                self._add_worker()
            self._wake()

    def _add_worker(self) -> None:
        try:
            with self._start_env():
                ours, process = _start(self._context, [*self._processes, self._wake_r, self._wake_w], None,
                                       self._initializer, self._initargs)
        except OSError as exc:
            if not self._processes:
                raise
            # as in run_tasks: with a low limit of open files (ulimit -n), go on with the workers there are
            logger.warning(f"{self._stage}: going on with {len(self._processes)} workers; the next could not be "
                           f"started: {exc}")
            self.size = len(self._processes)
            return
        self._processes[ours] = process
        self._starting.add(ours)

    def _wake(self) -> None:
        """Wake the pool's thread (under the lock)."""
        if not self._woken:
            self._woken = True
            self._wake_w.send_bytes(b"")

    def cancel(self, done: "queue.SimpleQueue") -> None:
        with self._lock:
            self._queue = deque(item for item in self._queue if item[0] is not done)

    def _dispatch(self) -> None:
        try:
            self._serve()
        except BaseException as exc:  # noqa: BLE001  (a bug here must not leave a caller waiting)
            error = WorkerPoolError(f"{self._stage}: the worker pool failed: {exc!r}. The worker pool was stopped.")
            error.__cause__ = exc
            self._stop(error)
        if self._abandoned:
            self.close()

    def abandon(self) -> None:
        """The finalizer of a dropped :class:`WorkerPool`: the pool's thread closes the pool. It takes no lock (the
        cyclic GC may run it in that thread, while the thread holds the lock) and starts nothing, and it does nothing
        in a forked child, whose copy of the pool is not its own."""
        if os.getpid() != self._pid:
            return
        self._abandoned = True
        with contextlib.suppress(OSError):
            self._wake_w.send_bytes(b"")

    def _serve(self) -> None:
        check = time.monotonic() + _CHECK_SECONDS
        while True:
            with self._lock:
                if self._closed or self._error is not None or self._abandoned:
                    return
                # No worker holds a next task while others are still starting: the first ready would take the two
                # longest tasks (the callers queue them longest first) while the others got the shorter ones.
                depth = 1 if self._starting else self.depth
                jobs = []
                for level in range(depth):
                    for conn, held in self._busy.items():
                        if not self._queue:
                            break
                        if len(held) == level:
                            done, tag, fn, task = self._queue.popleft()
                            held.append((done, tag))
                            jobs.append((conn, done, tag, fn, task))
                conns = [self._wake_r, *self._processes]
            again = False
            for conn, done, tag, fn, task in jobs:
                try:
                    payload = ForkingPickler.dumps((fn, task))
                except Exception as exc:  # noqa: BLE001  (the caller's: not picklable)
                    with self._lock:
                        self._busy[conn].remove((done, tag))
                    done.put((tag, False, exc))
                    again = True
                    continue
                try:
                    _send(conn, payload, self._processes[conn])
                except OSError as exc:
                    self._lose(conn, exc)
                    return
            if again:
                continue
            answered = connection.wait(conns, timeout=_CHECK_SECONDS)
            if time.monotonic() >= check:
                # as in run_tasks: a pipe that another process holds as well does not end with its worker
                for conn in _lost_ends(conns[1:], answered, self._processes):
                    self._lose(conn, None)
                    return
                check = time.monotonic() + _CHECK_SECONDS
            for conn in answered:
                if conn is self._wake_r:
                    with self._lock:
                        while self._wake_r.poll():
                            self._wake_r.recv_bytes()
                        self._woken = False
                    continue
                try:
                    message = conn.recv_bytes()
                except (EOFError, OSError) as exc:
                    self._lose(conn, exc)
                    return
                with self._lock:
                    if conn in self._starting:
                        self._starting.discard(conn)
                        self._busy[conn] = deque()
                        continue
                    done, tag = self._busy[conn].popleft()
                done.put((tag, True, message))

    def _lose(self, conn, cause: Optional[BaseException]) -> None:
        """A worker's pipe has ended: stop the pool with the error that says how."""
        with self._lock:
            if self._closed:
                return
            ready = conn not in self._starting
        error = _lost(self._processes[conn], ready, self._stage, self._memory)
        error.__cause__ = cause
        self._stop(error)

    def _waiting(self) -> list:
        """The ``done`` of every task queued or held by a worker, each once (under the lock); forgets the tasks."""
        waiting = {id(done): done for held in self._busy.values() for done, _ in held}
        waiting.update((id(item[0]), item[0]) for item in self._queue)
        self._busy.clear()
        self._queue.clear()
        return list(waiting.values())

    def _stop(self, error: WorkerPoolError) -> None:
        with self._lock:
            if self._error is not None:
                return
            self._error = error
            waiting = self._waiting()
            processes = list(self._processes.values())
        for process in processes:
            process.kill()
        for done in waiting:
            done.put((None, None, error))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            processes = list(self._processes.items())
            self._wake()
        # SIGKILL, as in run_tasks
        for _, process in processes:
            process.kill()
        if threading.current_thread() is not self._thread:
            self._thread.join()
        with self._lock:
            # The thread has stopped: every task it has not answered never will be.
            waiting = self._waiting() if self._error is None else []
        if waiting:
            error = WorkerPoolError(f"{self._stage}: the worker pool was closed before this task was answered.")
            for done in waiting:
                done.put((None, None, error))
        for conn, process in processes:
            conn.close()
            _wait_ended(process)
            with contextlib.suppress(ValueError):         # reaped elsewhere (see run_tasks)
                process.close()
        self._wake_r.close()
        self._wake_w.close()


class WorkerPool:
    """A persistent pool of up to ``size`` worker processes of the multiprocessing ``context`` (meant for spawn), each
    with a pipe of its own, for tasks submitted one at a time and answered in completion order.

    :meth:`submit` queues ``fn(task)`` with a ``tag`` and a ``done`` queue (a :class:`queue.SimpleQueue`, one per
    caller) and starts a worker when no worker is free for it, up to ``size``: the workers start as they are needed,
    in this thread, under ``start_env()`` (a context manager, for an environment they inherit), and
    ``initializer(*initargs)`` runs first in each. The pool's thread sends each task, pickled only then, to a worker
    that is ready and holds fewer than ``depth`` tasks (the one it runs and the next, which it starts as soon as it
    has sent its answer; those that hold fewest first, and only one task each while other workers are still
    starting), reads the answers as they come, as bytes, and puts ``(tag, True, bytes)`` on the task's ``done``:
    :func:`answer` gives its result or raises its exception. A task that cannot be pickled is answered
    ``(tag, False, error)``.

    A worker that ends (killed, or unable to start) stops the pool: every worker is killed, and the error, a
    :class:`WorkerPoolError` from :func:`_lost` (``stage``, ``memory``), is put as ``(None, None, error)`` on the
    ``done`` of every task that was queued or running, and raised by every later :meth:`submit`. :meth:`cancel` drops
    the tasks of a ``done`` that are not sent yet; the answers of its tasks already running go to it all the same.
    :meth:`close` kills the workers at once (they hold nothing that needs cleaning up), waits for them, and puts a
    :class:`WorkerPoolError` as ``(None, None, error)`` on the ``done`` of every task left unanswered; a pool that is
    dropped without it is closed by its thread once it is collected (unless a worker was lost first: then its
    pipes stay open until the process ends). Unlike :func:`run_tasks`, a task's ``SystemExit`` or
    ``KeyboardInterrupt`` is its answer, as in ``ProcessPoolExecutor``. A worker whose pipe another process holds as
    well (forked by another thread while it started) is found lost by its exit code within about
    ``2 * _CHECK_SECONDS``, as in :func:`run_tasks`, also while a task is being sent to it.
    """

    def __init__(self, size: int, *, context, initializer: Callable, initargs: tuple = (),
                 start_env: Callable = contextlib.nullcontext, stage: str = "Stage 2", memory: str = FEWER_WORKERS,
                 depth: int = 2):
        self._pool = _Pool(size, context=context, initializer=initializer, initargs=initargs, start_env=start_env,
                           stage=stage, memory=memory, depth=depth)
        # the pool's thread holds the _Pool, not this object, which can thus be collected
        self._abandon = weakref.finalize(self, self._pool.abandon)
        self._abandon.atexit = False                      # at exit, the workers end with their pipes

    @property
    def size(self) -> int:
        """The most workers the pool starts."""
        return self._pool.size

    @property
    def processes(self) -> int:
        """The worker processes started so far."""
        return self._pool.processes

    def submit(self, fn: Callable, task, tag: Hashable, done: "queue.SimpleQueue") -> None:
        """Queue ``fn(task)``; its answer goes to ``done`` with ``tag``. Raises the pool's :class:`WorkerPoolError`
        once a worker was lost, and RuntimeError once the pool is closed."""
        self._pool.submit(fn, task, tag, done)

    def cancel(self, done: "queue.SimpleQueue") -> None:
        """Drop the tasks of ``done`` that are not sent to a worker yet."""
        self._pool.cancel(done)

    def close(self) -> None:
        """Kill the workers, wait for them and the pool's thread, release the pipes, and tell every caller whose task
        is left unanswered."""
        self._abandon.detach()
        self._pool.close()


def answer(message: bytes):
    """The result of a task from its answer's bytes (:class:`WorkerPool`), or its exception raised."""
    ok, value = pickle.loads(message)
    if not ok:
        raise value
    return value
