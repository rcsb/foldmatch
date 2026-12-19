"""The process pools of the Stage 2s, which fail when a worker is lost: :func:`run_tasks`, one-shot (BLOSUM62), and
:class:`WorkerPool`, persistent (esm-codes, :class:`~foldmatch.search.code_alignment.CodeAlignmentPool`).

The standard pools can leave the parent waiting for ever for a task whose worker was killed (the out-of-memory
killer, say): ``multiprocessing.Pool`` starts another worker but not the task, and
``concurrent.futures.ProcessPoolExecutor``, which notices the death, still waits for the rest of a result whose
worker was killed while writing it (all workers share one result pipe, so it never ends). The executor's workers also
stay behind when the parent itself is killed.

Here every worker has a pipe of its own, whose other end only the parent holds, so a lost worker reads as the end of
its pipe, whatever it was doing, and a lost parent as the end of the worker's. A process that another thread forks
during a run (the workers of another call, say) holds these ends too, and then no pipe ends. So neither side relies on
the pipes alone: while the parent waits for a worker, between two messages or in the middle of one, it checks every
``_CHECK_SECONDS`` whether the worker has ended, however busy the other workers are; and a thread of each worker checks
as often whether the parent is still there, and ends the worker, also in the middle of a task (unless the task holds
the GIL, which the kernels do not), when it is not. In :func:`run_tasks` the calling thread does all the work: the
parent has no helper threads and no shared locks, so a process that forks workers stays as it was. :class:`WorkerPool`
has one thread of its own, which reads the answers as they come and hands out the next tasks, so that its workers do
not wait while the caller is busy; it is meant for spawn workers.

No call here waits in ``waitpid`` (as ``Process.join`` does): when SIGCHLD is ignored, macOS does not always wake it.
A worker reaped elsewhere (SIGCHLD ignored, a handler that calls ``waitpid``, another thread's multiprocessing
cleanup) has an exit code that is never known; it has ended when its process id is gone. The id can then be another
process's, so a worker once seen to have ended is never looked up or signalled again (:class:`_Worker`).
"""
import contextlib
import errno
import logging
import os
import pickle
import queue
import select
import signal
import socket
import struct
import threading
import time
import weakref
from collections import deque
from multiprocessing import connection, util
from multiprocessing.pool import ExceptionWithTraceback, MaybeEncodingError
from multiprocessing.reduction import ForkingPickler
from typing import Callable, Hashable, Iterable, List, Optional

logger = logging.getLogger(__name__)

#: Seconds between two checks of whether a worker that the parent waits for has ended, and of whether a worker's parent
#: has.
_CHECK_SECONDS = 1.0

#: A :class:`WorkerPool` worker that answered its last task within these seconds, times the number of workers (which all
#: wait for the same thread), gets its next one in advance. The time between two tasks matters only for tasks this
#: short. That the current task is as short is a guess, wrong at most once when long tasks follow without a pause.
_QUICK_SECONDS = 0.001

#: The bytes that a worker's pipe holds before its writer has to wait. It is a pair of sockets, which hold 8 KiB on
#: macOS (a one-way pipe 64 KiB): tasks and answers of megabytes took three times as long.
_PIPE_BYTES = 1 << 18

#: The errors of a system that has no room for another worker (open files, processes, memory): a run goes on with the
#: workers it has. Any other error is the caller's, such as the TimeoutError (an OSError) of a signal handler.
_NO_ROOM = {errno.EMFILE, errno.ENFILE, errno.EAGAIN, errno.ENOMEM}


class WorkerPoolError(RuntimeError):
    """A Stage-2 worker process ended without returning its task's result: it was killed (for example by the
    out-of-memory killer) or could not start (a script without an ``if __name__ == "__main__":`` guard). The pool
    is stopped; a persistent :class:`~foldmatch.search.code_alignment.CodeAlignmentPool` starts a new one at its next
    batch."""


def _end_with(parent: int, child: bool) -> None:
    """In a worker: start the thread that ends it within ``_CHECK_SECONDS`` of its parent's end, also in the middle of
    a task (unless that holds the GIL). The end of its pipe does not always tell: every process forked from the parent
    since holds the other end. ``parent``: the process id of the parent, whose ``child`` the worker is unless a
    forkserver started it."""
    if os.name != "posix":
        return                                            # nothing is forked, so the pipe ends with the parent

    def there() -> bool:
        if child:
            return os.getppid() == parent                 # the id of another process once the parent has ended
        try:
            os.kill(parent, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True

    def watch():
        while there():
            time.sleep(_CHECK_SECONDS)
        os._exit(1)

    # No room for a thread (Linux counts them as processes): the end of the pipe must do, rather than fail the run.
    with contextlib.suppress(RuntimeError):
        threading.Thread(target=watch, name="foldmatch-worker-parent", daemon=True).start()


def _work(conn, parent, parent_ends, fn, initializer, initargs):
    """A worker: announce that it is ready, then answer every task with ``(True, result)`` or ``(False, error)``
    until the parent closes the pipe or ends (:func:`_end_with`)."""
    _end_with(*parent)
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


def _pool_work(conn, parent, parent_ends, initializer, initargs):
    """A worker of a :class:`WorkerPool`: as :func:`_work`, for tasks ``(function, argument)``, which a thread of its
    own reads as they come (the parent never waits to send one, and a worker holds the next task while it runs one).
    Unlike :func:`_work` (and ``multiprocessing.Pool``), it answers any exception a task raises, ``SystemExit`` and
    ``KeyboardInterrupt`` too, as ``ProcessPoolExecutor`` does."""
    _end_with(*parent)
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


class _Worker:
    """A worker process and the parent's end of its pipe, which is non-blocking (:func:`_send`, :func:`_recv`)."""

    def __init__(self, conn, process):
        self.conn, self.process, self.pid = conn, process, process.pid
        self._ended = False                               # for good: its id can be another process's since

    @property
    def exitcode(self) -> Optional[int]:
        """None while it runs, and when it was reaped elsewhere."""
        return self.process.exitcode

    def ended(self) -> bool:
        """Whether it has ended, without waiting."""
        if not self._ended:
            if self.process.exitcode is not None:
                self._ended = True
            elif os.name == "posix":                      # elsewhere nothing else reaps it, and os.kill would end it
                try:
                    os.kill(self.pid, 0)
                except (ProcessLookupError, PermissionError):
                    self._ended = True                    # reaped elsewhere (and the id is now another user's)
        return self._ended

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait for its end, for at most ``timeout`` seconds (``None``: for ever); whether it has ended."""
        deadline = None if timeout is None else time.monotonic() + timeout
        delay = 0.0005
        while not self.ended():
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(delay)
            delay = min(2 * delay, 0.05)
        return True

    def kill(self) -> None:
        """SIGKILL, not SIGTERM: forked workers have the parent's signal handlers, and one that ignores SIGTERM
        (uvicorn's, say) would make :meth:`release` wait for ever. They hold nothing that needs cleaning up."""
        if not self.ended():
            self.process.kill()

    def release(self) -> None:
        """Close its pipe, wait for its end, and release its ``Process``. It can be called again."""
        self.conn.close()
        self.wait()
        with contextlib.suppress(ValueError, AttributeError):       # released already, or its start was interrupted
            if self.process.exitcode is None:
                # Reaped elsewhere. multiprocessing would take it for running for good: close() would refuse it, and
                # at exit it would send SIGTERM to its id, whosever that is by then. 255: an unknown exit code, as in
                # asyncio.
                self.process._popen.returncode = 255
            self.process.close()


def _end(workers: Iterable[_Worker]) -> None:
    """Kill and release the workers. An exception meanwhile (a signal handler's, while this waits) is raised once all
    are."""
    workers, raised = list(workers), None
    for step in (_Worker.kill, _Worker.release):
        for worker in workers:
            for _ in range(5):                            # again after an exception; not for ever if it is the step's
                try:
                    step(worker)
                    break
                except BaseException as exc:  # noqa: BLE001  (raised below)
                    raised = raised or exc
    try:
        if raised is not None:
            raise raised
    finally:
        raised = None                                     # else this frame and the exception would keep each other


def _widen(conn) -> None:
    """Let the pipe hold ``_PIPE_BYTES`` in each direction, if the system allows it."""
    try:
        fd = os.dup(conn.fileno())
        try:
            end = socket.socket(fileno=fd)
        except BaseException:
            os.close(fd)
            raise
        with end:
            end.setblocking(True)                         # socket.setdefaulttimeout() makes it non-blocking, and conn
            end.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _PIPE_BYTES)
            end.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _PIPE_BYTES)
    except OSError as exc:
        if exc.errno not in _NO_ROOM | {errno.ENOBUFS}:   # a signal handler's TimeoutError, say
            raise


def _start(context, workers: dict, others: tuple, fn, initializer, initargs) -> None:
    """Start a worker and add it to ``workers`` (the parent's end of its pipe -> the worker); ``others``: the ends of
    other pipes that it must not hold. ``fn`` None: a worker of a :class:`WorkerPool` (:func:`_pool_work`)."""
    ours, theirs = context.Pipe()
    process = None
    try:
        if os.name == "posix":
            _widen(ours)
            _widen(theirs)
            os.set_blocking(ours.fileno(), False)
        method = context.get_start_method()
        inherited = [*workers, *others, ours] if method == "fork" else []
        parent = (os.getpid(), method != "forkserver")
        if fn is None:
            target, args = _pool_work, (theirs, parent, inherited, initializer, initargs)
        else:
            target, args = _work, (theirs, parent, inherited, fn, initializer, initargs)
        process = context.Process(target=target, args=args, daemon=True)
        process.start()
        workers[ours] = _Worker(ours, process)
    except BaseException as exc:
        workers.pop(ours, None)
        popen = _interrupted_launch(exc, process)
        if popen is not None and process._popen is None:
            process._popen = popen
        if process is not None and process.pid is not None:                 # started: a signal handler raised since
            _end([_Worker(ours, process)])
        ours.close()
        raise
    finally:
        theirs.close()                                    # the worker's alone: its death ends the pipe


def _interrupted_launch(exc: BaseException, process):
    """The ``Popen`` of ``process``, whose start ``exc`` ended, if its process id is known, or None: only the local
    variables of multiprocessing's ``_launch`` know it. Otherwise close its pipes. ``popen_fork`` leaves them open when
    it fails to open the second one (too many open files) or to fork: every run at the limit would leak some, until no
    worker can start. And a process that was started all the same (a signal handler raised before its id was stored)
    ends with them; waiting for whoever holds ``exc`` to drop it, it would keep this process from ending."""
    tb = exc.__traceback__
    while tb is not None:
        frame, tb = tb.tb_frame, tb.tb_next
        module = frame.f_globals.get("__name__", "")
        if frame.f_code.co_name != "_launch" or not module.startswith("multiprocessing.popen_"):
            continue                                      # its f_locals are not read: with exc, they would be a cycle
        names = frame.f_locals
        if names.get("process_obj") is not process:
            continue                                      # an earlier start's: a handler can raise one object twice
        popen = names["self"]
        if getattr(popen, "pid", None) is not None:
            return popen
        if module == "multiprocessing.popen_fork":        # it closes none of them before it has forked
            for name in ("parent_r", "child_w", "child_r", "parent_w"):
                if isinstance(names.get(name), int):
                    os.close(names[name])
        else:
            popen.close()
        return None
    return None


def _ready(worker: _Worker, event: int) -> None:
    """Wait until the worker's pipe can be read or written (``event``: ``select.POLLIN`` or ``POLLOUT``). EOFError when
    the worker ends first: a pipe that another process holds as well does not end with it."""
    poll = select.poll()
    poll.register(worker.conn.fileno(), event)
    while not poll.poll(1000 * _CHECK_SECONDS):
        if worker.ended() and not poll.poll(0):
            raise EOFError(f"the worker {worker.pid} ended in the middle of a message")


def _send(worker: _Worker, payload) -> None:
    """``send_bytes(payload)`` on the worker's pipe (the same bytes on the wire), which raises EOFError or a
    ConnectionError when the worker has ended, also when its pipe has not (:func:`_ready`)."""
    if os.name != "posix":
        worker.conn.send_bytes(payload)
        return
    n = len(payload)
    header = struct.pack("!i", n) if n <= 0x7fffffff else struct.pack("!i", -1) + struct.pack("!Q", n)
    fd = worker.conn.fileno()
    for part in (header, payload):
        view = memoryview(part).cast("B")
        while view:
            try:
                view = view[os.write(fd, view):]
            except BlockingIOError:
                _ready(worker, select.POLLOUT)


def _recv(worker: _Worker):
    """``recv_bytes()`` on the worker's pipe (the bytes, or a bytearray when they are many), which raises EOFError or a
    ConnectionError when the worker has ended, as :func:`_send`."""
    if os.name != "posix":
        return worker.conn.recv_bytes()
    n, = struct.unpack("!i", _read(worker, 4))
    if n == -1:
        n, = struct.unpack("!Q", _read(worker, 8))
    return _read(worker, n)


#: The most bytes read at once: macOS refuses a readv of 2 GiB.
_MOST = 1 << 30


def _read(worker: _Worker, n: int):
    """``n`` bytes of the worker's pipe."""
    fd, data, got = worker.conn.fileno(), None, 0
    while got < n:
        try:
            if data is None:
                part = os.read(fd, min(n, 1 << 16))
                if len(part) == n:
                    return part
                count = len(part)
                if count:
                    data = bytearray(n)
                    data[:count] = part
            else:
                count = os.readv(fd, [memoryview(data)[got:got + _MOST]])
        except BlockingIOError:
            _ready(worker, select.POLLIN)
            continue
        if not count:
            raise EOFError
        got += count
    return b"" if data is None else data


def _lost_ends(ends, answered, workers) -> list:
    """Those of ``ends`` (not ``answered``) whose worker has ended with nothing left to read in its pipe."""
    return [conn for conn in ends if conn not in answered and workers[conn].ended() and not conn.poll()]


#: What :func:`_lost` says after a worker that was ready was lost, about its memory.
FEWER_WORKERS = ("If it was killed by the out-of-memory killer, fewer workers (--align-workers, num_workers) need "
                 "less memory")


def _lost(worker: _Worker, ready: bool, stage: str = "Stage 2", memory: str = FEWER_WORKERS) -> WorkerPoolError:
    """The error for a worker that ended without answering: its pipe ended, or it has an exit code (``stage``
    starts the message; ``memory``: the advice after a worker that was ready)."""
    ended = worker.wait(1)
    code = worker.exitcode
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
    :class:`WorkerPoolError`. Any other exception, such as a signal handler's, reaches the caller as it is. No worker
    is left when this returns or raises. (Except for a signal handler that raises in the very moment in which a process
    is created, as in any use of multiprocessing: Python can drop its exception, or that worker, whose id is not known,
    ends by itself but is not reaped, or leaves two files open. With forkserver it can also stay, and keep this process
    from ending.)
    ``initializer(*initargs)`` runs first in every worker; one that raises is a worker that could not start."""
    tasks = deque(tasks)
    missing = len(tasks)
    results: List = []
    started = {}                                          # the parent's end of its pipe -> the worker
    ready = set()                                         # the ends whose worker has started
    try:
        for _ in range(min(workers, missing)):
            try:
                _start(context, started, (), fn, initializer, initargs)
            except OSError as exc:
                if not started or exc.errno not in _NO_ROOM:
                    raise
                # A worker takes three open files here and two in a multiprocessing.Pool: with very many CPUs and a
                # low limit (ulimit -n), that must not fail a run that would have worked.
                logger.warning(f"Stage 2: going on with {len(started)} workers; the next could not be started: {exc}")
                break
        waiting = set(started)                            # the ends that will send something
        check = time.monotonic() + _CHECK_SECONDS
        while missing:
            answered = connection.wait(waiting, timeout=_CHECK_SECONDS)
            if time.monotonic() >= check:
                # A process that another thread forked while a worker was starting holds the worker's end of its pipe
                # as well, so that the pipe does not end with the worker. Whether it has ended tells instead, checked
                # every _CHECK_SECONDS however busy the other workers are.
                for conn in _lost_ends(waiting, answered, started):
                    raise _lost(started[conn], conn in ready)
                check = time.monotonic() + _CHECK_SECONDS
            for conn in answered:
                try:
                    message = _recv(started[conn])
                    # The next task first: the worker need not wait while its result is unpickled.
                    if tasks:
                        _send(started[conn], ForkingPickler.dumps(tasks.popleft()))
                    else:
                        waiting.discard(conn)             # idle from here on: its end would lose nothing
                except (EOFError, ConnectionError) as exc:    # not any OSError: a signal handler's TimeoutError is one
                    raise _lost(started[conn], conn in ready) from exc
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
        _end(started.values())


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
        self._lock = threading.RLock()                    # re-entered by close()
        self._joining = threading.RLock()                 # one closer at a time joins the thread
        self._processes = {}                              # the parent's end of its pipe -> the worker, every one
        self._busy = {}                                   # end of a ready worker -> deque of (done, tag) it holds
        self._since = {}                                  # end of a ready worker -> when it began its current task
        self._quick = set()                               # ends of the workers whose last answer came quickly
        self._queue: deque = deque()                      # (done, tag, fn, task) not sent yet
        self._cancelled: deque = deque()                  # the done whose tasks are to be dropped from the queue
        self._error: Optional[WorkerPoolError] = None
        self._closed = False
        self._abandoned = False                           # its WorkerPool was dropped
        self._released = False                            # the thread has killed the workers and releases them
        self._pid = os.getpid()
        self._wake_r, self._wake_w = connection.Pipe(duplex=False)
        self._woken = False
        self._thread = threading.Thread(target=self._dispatch, name="foldmatch-workerpool", daemon=True)
        self._thread.start()
        # A pool still open when the process ends: closed before multiprocessing's own clean-up, which would end the
        # workers under the pool's thread, and before the interpreter stops that thread wherever it is.
        self._at_exit = util.Finalize(None, _close_at_exit, args=(weakref.ref(self),), exitpriority=10)

    @property
    def processes(self) -> int:
        return len(self._processes)

    @property
    def _starting(self) -> int:
        """The workers that are not ready yet (under the lock)."""
        return len(self._processes) - len(self._busy)

    def submit(self, fn: Callable, task, tag: Hashable, done: "queue.SimpleQueue") -> None:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("the worker pool is closed")
            self._drop_cancelled()
            self._queue.append((done, tag, fn, task))
            idle = sum(not held for held in self._busy.values())
            if len(self._queue) > idle + self._starting and len(self._processes) < self.size:
                self._add_worker()
            self._wake()

    def _add_worker(self) -> None:
        try:
            with self._start_env():
                _start(self._context, self._processes, (self._wake_r, self._wake_w), None, self._initializer,
                       self._initargs)
        except OSError as exc:
            if not self._processes or exc.errno not in _NO_ROOM:
                raise
            # as in run_tasks: with a low limit of open files (ulimit -n), go on with the workers there are
            logger.warning(f"{self._stage}: going on with {len(self._processes)} workers; the next could not be "
                           f"started: {exc}")
            self.size = len(self._processes)

    def _wake(self) -> None:
        """Wake the pool's thread (under the lock)."""
        if not self._woken:
            self._wake_w.send_bytes(b"")
            self._woken = True                            # only now: a signal handler can raise before the byte is sent

    def cancel(self, done: "queue.SimpleQueue") -> None:
        # No lock: the cyclic GC, which can run in a thread that holds it, cancels when it closes a suspended generator
        # (CodeAlignmentPool.run). The next to look at the queue drops the tasks.
        self._cancelled.append(done)

    def _drop_cancelled(self) -> None:
        """Drop the queued tasks of the cancelled (under the lock)."""
        while self._cancelled:
            done = self._cancelled.popleft()
            self._queue = deque(item for item in self._queue if item[0] is not done)

    def _dispatch(self) -> None:
        """The pool's thread: serve the tasks until the pool is closed, dropped or loses a worker, then release it."""
        try:
            self._serve()
        except BaseException as exc:  # noqa: BLE001  (a bug here must not leave a caller waiting)
            error = WorkerPoolError(f"{self._stage}: the worker pool failed: {exc!r}. The worker pool was stopped.")
            error.__cause__ = exc
            self._stop(error)
        self._release()

    def abandon(self) -> None:
        """The finalizer of a dropped :class:`WorkerPool`: the pool's thread releases the pool. It takes no lock (the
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
                self._drop_cancelled()
                # A next task waits for its worker also while another has nothing to do. The callers queue their longest
                # tasks first, so it would wait longest behind the first ones: only a worker whose last answer came
                # quickly gets it, and none while others are still starting.
                depth = 1 if self._starting else self.depth
                jobs = []
                for level in range(depth):
                    for conn, held in self._busy.items():
                        if not self._queue:
                            break
                        if len(held) == level and (level == 0 or conn in self._quick):
                            if level == 0:
                                self._since[conn] = time.monotonic()
                            done, tag, fn, task = self._queue.popleft()
                            held.append((done, tag))
                            jobs.append((conn, done, tag, fn, task))
                # What comes after a pause can be the long tasks of another batch.
                self._quick.difference_update([conn for conn, held in self._busy.items() if not held])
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
                    _send(self._processes[conn], payload)
                except (EOFError, ConnectionError) as exc:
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
                    message = _recv(self._processes[conn])
                except (EOFError, ConnectionError) as exc:
                    self._lose(conn, exc)
                    return
                with self._lock:
                    if conn not in self._busy:            # its first message: it is ready
                        self._busy[conn] = deque()
                        continue
                    done, tag = self._busy[conn].popleft()
                    now, quick = time.monotonic(), _QUICK_SECONDS * len(self._processes)
                    (self._quick.add if now - self._since[conn] < quick else self._quick.discard)(conn)
                    self._since[conn] = now               # when it began its next task, if it holds one
                done.put((tag, True, message))

    def _lose(self, conn, cause: Optional[BaseException]) -> None:
        """A worker's pipe has ended: stop the pool with the error that says how."""
        with self._lock:
            if self._closed:
                return
            ready = conn in self._busy
        error = _lost(self._processes[conn], ready, self._stage, self._memory)
        error.__cause__ = cause
        self._stop(error)

    def _waiting(self) -> list:
        """The ``done`` of every task queued or held by a worker, each once (under the lock); forgets the tasks."""
        self._drop_cancelled()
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
        for worker in self._processes.values():
            worker.kill()
        for done in waiting:
            done.put((None, None, error))

    def _release(self) -> None:
        """In the pool's thread, once it serves no more: tell every caller still waiting (those of a lost worker were
        told), then kill and release the workers. The wake pipe stays open for :meth:`close` and :meth:`abandon`,
        which can come at any time."""
        with self._lock:
            waiting = self._waiting() if self._error is None else []
            self._released = True                         # from here on only this thread signals the workers
        if waiting:
            error = WorkerPoolError(f"{self._stage}: the worker pool was closed before this task was answered.")
            for done in waiting:
                done.put((None, None, error))
        _end(self._processes.values())
        self._at_exit.cancel()

    def close(self) -> None:
        if os.getpid() != self._pid:
            return                                        # a forked child's copy: the workers are its parent's
        # In the middle of submit() or close(), when a signal handler or the cyclic GC closes the pool. The pool's
        # thread needs the lock to end, so it cannot be waited for here; it releases the pool by itself. And a join
        # inside a join of the same thread can wait for itself.
        nested = self._lock._is_owned() or self._joining._is_owned()
        with self._lock:
            if not self._closed:
                self._closed = True
                self._wake()
                if not self._released:                    # here too: the thread may be sending to a busy worker
                    for worker in self._processes.values():
                        worker.kill()
        if nested or threading.current_thread() is self._thread:
            return
        with self._joining:
            self._thread.join()
            self._wake_r.close()
            self._wake_w.close()


def _close_at_exit(pool: "weakref.ref[_Pool]") -> None:
    pool = pool()
    if pool is not None:
        pool.close()


class WorkerPool:
    """A persistent pool of up to ``size`` worker processes of the multiprocessing ``context`` (meant for spawn), each
    with a pipe of its own, for tasks submitted one at a time and answered in completion order.

    :meth:`submit` queues ``fn(task)`` with a ``tag`` and a ``done`` queue (a :class:`queue.SimpleQueue`, one per
    caller) and starts a worker when no worker is free for it, up to ``size``: the workers start as they are needed,
    in this thread, under ``start_env()`` (a context manager, for an environment they inherit), and
    ``initializer(*initargs)`` runs first in each. The pool's thread sends each task, pickled only then, to a worker
    that is ready and holds fewer than ``depth`` tasks (the one it runs and, if it answered the one before quickly, the
    next, which it starts as soon as it has sent its answer; those that hold fewest first, and only one task each
    while other workers are still starting), reads the answers as they come, as bytes, and puts
    ``(tag, True, bytes)`` on the task's ``done``: :func:`answer` gives its result or raises its exception. A task
    that cannot be pickled is answered ``(tag, False, error)``.

    A worker that ends (killed, or unable to start) stops the pool: every worker is killed, and the error, a
    :class:`WorkerPoolError` from :func:`_lost` (``stage``, ``memory``), is put as ``(None, None, error)`` on the
    ``done`` of every task that was queued or running, and raised by every later :meth:`submit`. :meth:`cancel` drops
    the tasks of a ``done`` that are not sent yet; the answers of its tasks already running go to it all the same.
    :meth:`close` kills the workers at once (they hold nothing that needs cleaning up), waits for them, and puts a
    :class:`WorkerPoolError` as ``(None, None, error)`` on the ``done`` of every task left unanswered; a pool that is
    dropped without it is closed by its thread once it is collected. Unlike :func:`run_tasks`, a task's
    ``SystemExit`` or ``KeyboardInterrupt`` is its answer, as in ``ProcessPoolExecutor``. A worker whose pipe another
    process holds as well (forked by another thread while it started) is found lost by its exit code within about
    ``2 * _CHECK_SECONDS``, as in :func:`run_tasks`, also in the middle of a message.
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
