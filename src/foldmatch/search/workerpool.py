"""The process pool of the BLOSUM62 Stage 2: :func:`run_tasks`, which fails when a worker is lost.

The standard pools can leave the parent waiting for ever for a task whose worker was killed (the out-of-memory
killer, say): ``multiprocessing.Pool`` starts another worker but not the task, and
``concurrent.futures.ProcessPoolExecutor``, which notices the death, still waits for the rest of a result whose
worker was killed while writing it (all workers share one result pipe, so it never ends). The executor's workers also
stay behind when the parent itself is killed.

Here every worker has a pipe of its own, whose other end only the parent holds, so a lost worker always reads as the
end of its pipe, whatever it was doing, and a lost parent as the end of the worker's. The calling thread does all the
work: there are no helper threads and no shared locks, so a process that forks workers stays as it was.
"""
import logging
import pickle
import signal
from collections import deque
from multiprocessing import connection
from multiprocessing.pool import ExceptionWithTraceback, MaybeEncodingError
from typing import Callable, Iterable, List

logger = logging.getLogger(__name__)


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


def _start(context, earlier, fn, initializer, initargs):
    """``(the parent's end of its pipe, the process)`` of a new worker; ``earlier``: the parent's ends so far."""
    ours, theirs = context.Pipe()
    try:
        inherited = [*earlier, ours] if context.get_start_method() == "fork" else []
        process = context.Process(target=_work, args=(theirs, inherited, fn, initializer, initargs), daemon=True)
        process.start()
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()                                    # the worker's alone: its death ends the pipe
    return ours, process


def _lost(process, ready: bool) -> WorkerPoolError:
    """The error for a worker whose pipe has ended."""
    process.join(1)
    code = process.exitcode
    if code is None:
        how = "closed its pipe"
    elif code < 0:
        try:
            how = f"was killed by {signal.Signals(-code).name}"
        except ValueError:
            how = f"was killed by signal {-code}"
    else:
        how = f"ended with exit code {code}"
    if ready:
        why = ("without returning its task. If it was killed by the out-of-memory killer, fewer workers "
               "(--align-workers, num_workers) need less memory")
    else:
        why = ("before it was ready. It may have been killed by the out-of-memory killer, or, where workers are "
               "spawned (macOS, Windows), the script that runs this Stage 2 does not guard its entry point with "
               "'if __name__ == \"__main__\":'")
    return WorkerPoolError(f"Stage 2: a worker process {how} {why}. The worker pool was stopped.")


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
        while missing:
            for conn in connection.wait(waiting):
                try:
                    message = conn.recv_bytes()
                    # The next task first: the worker need not wait while its result is unpickled.
                    if tasks:
                        conn.send(tasks.popleft())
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
        # (uvicorn's, say) would make join() wait for ever. The workers hold nothing that needs cleaning up.
        for process in processes.values():
            process.kill()
        for conn, process in processes.items():
            conn.close()
            process.join()
            process.close()
