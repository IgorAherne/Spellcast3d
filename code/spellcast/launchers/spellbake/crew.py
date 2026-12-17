"""A bake's texels shaded by a crew of worker processes.

numpy lets go of Python's lock only inside its loops, and a dozen threads that each run many short loops
mostly wait for one another: a bake's shading kept 6 or 7 of 16 cores busy, however its threads were set.
A process has a lock of its own. So the bands of a large bake are handed to single-threaded workers: each
makes a band's samples (raster.Sampler), shades them (bake._Job.shade) and writes the band's texel means
straight into the maps, which lie in shared memory - bands never share a row. What shading reads (the high
poly with its mip pyramids, the low poly) is pickled once with its arrays out of band, into shared memory
too, and every worker reads it in place: a crew holds one copy of the high poly, however many workers it
has. A band is the same samples, summed in the same order, wherever it is shaded, so the files are the same
as from one process.

The workers are started once the bake holds the job, so that their number fits the RAM then free (bake._start_crew),
and take one line of JSON at a time on stdin. They end when it closes: none outlives the
bake that started it.
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import queue
import subprocess
import sys
import threading
import traceback
from collections.abc import Callable
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from typing import Any

import numpy as np

_CODE = str(Path(__file__).resolve().parents[3])        # spellcast/ram.py is stdlib only: it imports here too
if _CODE not in sys.path:
    sys.path.append(_CODE)
from spellcast.ram import free_mb as free_ram_mb  # noqa: E402

_BOOT = "import sys; sys.path.insert(0, {root!r}); from spellbake import crew; crew.main()"
# A worker that has not answered a job within this long is taken for lost (it reads the job from shared
# memory and builds two ray scenes: a fraction of a second).
READY_TIMEOUT = 120.0


class CrewError(Exception):
    """The crew could not do its work (a worker failed to start, died or reported an error)."""


# ---------------------------------------------------------------------- shared memory


def share(thing: Any) -> tuple[shared_memory.SharedMemory, dict[str, Any]]:
    """``thing`` pickled with its arrays laid end to end in a block of shared memory -> the block (keep it
    until every reader is done) and what a reader needs to load ``thing`` from it (``load``)."""
    buffers: list[pickle.PickleBuffer] = []
    data = pickle.dumps(thing, protocol=5, buffer_callback=buffers.append)
    views = [buffer.raw() for buffer in buffers]
    spans, end = [], 0
    for view in views:
        spans.append((end, view.nbytes))
        end += -(-view.nbytes // 64) * 64               # each array on a cache line of its own
    block = shared_memory.SharedMemory(create=True, size=max(end, 1))
    for (start, size), view in zip(spans, views):
        block.buf[start:start + size] = view
    return block, {"name": block.name, "pickle": base64.b64encode(data).decode("ascii"), "spans": spans}


def _opened(name: str) -> shared_memory.SharedMemory:
    """Another process's block, opened by its name. Off Windows, Python 3.11 also signs an opened block up with the
    opening process's resource tracker, which then removes the block's name when that process ends - under the
    owner and the other workers - and warns of a leak in the log: the block is its maker's to remove (release)."""
    block = shared_memory.SharedMemory(name=name)
    if os.name != "nt":
        resource_tracker.unregister(block._name, "shared_memory")      # type: ignore[attr-defined]
    return block


def load(shared: dict[str, Any]) -> tuple[shared_memory.SharedMemory, Any]:
    """What ``share`` laid out, read in place: its arrays are views of the block, and cannot be written."""
    block = _opened(shared["name"])
    buffers = [block.buf[start:start + size].toreadonly() for start, size in shared["spans"]]
    return block, pickle.loads(base64.b64decode(shared["pickle"]), buffers=buffers)


def arrays_block(layout: list[tuple[tuple[int, ...], str]], name: str | None = None
                 ) -> tuple[shared_memory.SharedMemory, list[np.ndarray]]:
    """Arrays of the given (shape, dtype)s in one block of shared memory: a new one, all zeros, or the block
    ``name`` another process made with the same layout."""
    sizes = [int(np.prod(shape)) * np.dtype(dtype).itemsize for shape, dtype in layout]
    block = (_opened(name) if name is not None
             else shared_memory.SharedMemory(create=True, size=max(sum(sizes), 1)))
    arrays, start = [], 0
    for (shape, dtype), size in zip(layout, sizes):
        arrays.append(np.ndarray(shape, dtype=dtype, buffer=block.buf[start:start + size]))
        start += size
    return block, arrays


# ---------------------------------------------------------------------- the worker's side


def main() -> None:
    """A worker: a line of JSON in, a line out, until stdin closes.

    {"job": share()'s answer for bake.job_parts, "maps": bake.shared_maps's}  ->  {"ready": true}
    {"band": index}                              ->  {"band": index, "samples", "misses", "fallbacks"}
    {"fill": {...}}                              ->  bake.fill_part's answer
    A failure answers {"error": text}.
    """
    from . import bake                      # (this module is imported by bake, never the other way at import)

    # The answers go out on the pipe the worker was given; whatever else writes to standard output from here
    # on (a library's own print, in Python or below it) lands on standard error, not between two answers.
    stdin, stdout = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    state: dict[str, Any] = {}
    kept: list[Any] = []                    # the blocks, for as long as the arrays in them are in use
    for line in stdin:
        try:
            message = json.loads(line)
            if "job" in message:
                block, parts = load(message["job"])
                kept.append(block)
                state["job"], state["sampler"] = bake.job_from(parts)
                block, state["maps"] = bake.shared_maps(state["job"], message["maps"])
                kept.append(block)
                answer: dict[str, Any] = {"ready": True}
            elif "band" in message:
                samples, misses, fallbacks = bake.shade_band(state["job"], state["sampler"], state["maps"],
                                                             int(message["band"]))
                answer = {"band": message["band"], "samples": samples, "misses": misses, "fallbacks": fallbacks}
            elif "fill" in message:
                answer = bake.fill_part(state["job"], state["maps"], message["fill"])
            else:
                raise ValueError(f"no such request: {sorted(message)}")
        except BaseException as error:      # (the bake goes on in its own process, and says why)
            answer = {"error": "".join(traceback.format_exception_only(type(error), error)).strip()}
            traceback.print_exc()
        stdout.write(json.dumps(answer).encode("utf-8") + b"\n")
        stdout.flush()


# ---------------------------------------------------------------------- the bake's side


class Crew:
    """``size`` worker processes, started at once and waiting for their job."""

    def __init__(self, size: int) -> None:
        root = str(Path(__file__).resolve().parents[1])
        # One thread each: a worker's own libraries start no pools beside the other workers'.
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        self._lock = threading.Lock()
        self.workers: list[subprocess.Popen[bytes]] = []
        try:
            for _ in range(size):
                self.workers.append(subprocess.Popen(
                    [sys.executable, "-c", _BOOT.format(root=root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    env=env, creationflags=flags))
        except OSError as error:
            self.close()
            raise CrewError(f"a worker could not be started ({error})") from error

    def __len__(self) -> int:
        return len(self.workers)

    @staticmethod
    def _ask(worker: subprocess.Popen[bytes], request: dict[str, Any]) -> dict[str, Any]:
        stdin, stdout = worker.stdin, worker.stdout
        assert stdin is not None and stdout is not None
        try:
            stdin.write(json.dumps(request).encode("utf-8") + b"\n")
            stdin.flush()
            line = stdout.readline()
        except (OSError, ValueError) as error:
            raise CrewError(f"a worker went away ({error})") from error
        if not line:
            raise CrewError(f"a worker ended early (exit code {worker.poll()})")
        answer = json.loads(line)
        if "error" in answer:
            raise CrewError(str(answer["error"]))
        return answer

    def each(self, requests: list[dict[str, Any]], heard: Callable[[int, int], None] | None = None,
             timeout: float | None = None) -> list[dict[str, Any]]:
        """The requests, each answered by whichever worker is free -> the answers in the requests' order.
        ``heard(done, of)`` is called on this thread as they come in and about ten times a second meanwhile
        (it may raise to stop the work: the crew is then to be closed). CrewError when a worker fails."""
        todo: queue.SimpleQueue[int | None] = queue.SimpleQueue()
        for index in range(len(requests)):
            todo.put(index)
        results: queue.SimpleQueue[tuple[int, Any]] = queue.SimpleQueue()

        def serve(worker: subprocess.Popen[bytes]) -> None:
            while (index := todo.get()) is not None:
                try:
                    results.put((index, self._ask(worker, requests[index])))
                except BaseException as error:
                    results.put((index, error))
                    return

        threads = [threading.Thread(target=serve, args=(worker,), name="spellbake-crew", daemon=True)
                   for worker in self.workers]
        for thread in threads:
            thread.start()
        answers: list[Any] = [None] * len(requests)
        done, waited = 0, 0.0
        try:
            while done < len(requests):
                try:
                    index, answer = results.get(timeout=0.1)
                except queue.Empty:
                    waited += 0.1
                    if timeout is not None and waited > timeout:
                        raise CrewError("the workers did not answer") from None
                    if heard is not None:
                        heard(done, len(requests))
                    continue
                if isinstance(answer, BaseException):
                    raise answer if isinstance(answer, CrewError) else CrewError(str(answer))
                answers[index], done, waited = answer, done + 1, 0.0
                if heard is not None:
                    heard(done, len(requests))
        finally:
            for _ in threads:
                todo.put(None)
        for thread in threads:
            thread.join()
        return answers

    def everyone(self, request: dict[str, Any], timeout: float = READY_TIMEOUT) -> None:
        """The same request to every worker, at once; CrewError unless all answer."""
        failures: list[BaseException] = []

        def ask(worker: subprocess.Popen[bytes]) -> None:
            try:
                self._ask(worker, request)
            except BaseException as error:
                failures.append(error)

        threads = [threading.Thread(target=ask, args=(worker,), name="spellbake-crew", daemon=True)
                   for worker in self.workers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout)
        if failures or any(thread.is_alive() for thread in threads):
            raise CrewError(str(failures[0]) if failures else "a worker did not answer")

    def close(self) -> None:
        """Ends the workers (at once: whatever they were doing is no longer wanted)."""
        with self._lock:
            workers, self.workers = self.workers, []
        for worker in workers:
            for stream in (worker.stdin, worker.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def release(block: shared_memory.SharedMemory | None) -> None:
    """Lets go of a block (the memory goes once every process has): its arrays must be out of use."""
    if block is None:
        return
    try:
        block.close()
    except BufferError:                     # an array still looks into it: freed when the process ends
        pass
    try:
        block.unlink()
    except (OSError, FileNotFoundError):
        pass
