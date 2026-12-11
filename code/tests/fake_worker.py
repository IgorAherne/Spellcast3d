"""A stand-in for Omni-Texture's workers (launchers/omnitexture_worker.py; stdlib only): one JSON command a line on
stdin, one JSON answer a line on stdout, its log on stderr (the hub reads both as one).

{"do": "echo"} answers {"ok": true}; "error" answers an error of the artist's ({"error": "...", "kind": "user"});
"sleep" never answers and does nothing (a worker stuck in a call that never returns); "abort" prints a CUDA error as
the engines do and aborts, held at its end for "linger" seconds by exit_holder.py (a driver tearing down a faulted
context); "helper-aborts" starts a process (its console this one's) that aborts, then answers; "survive" takes an
access violation in a ctypes call, which ctypes turns into an OSError, then answers.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def answer(body: dict) -> None:
    print(json.dumps(body), flush=True)


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spellcast" / "launchers"))
import _stacks  # noqa: E402  (as the workers: the hub may ask for its threads' stacks)

_stacks.answer_requests()
for line in sys.stdin:
    command = json.loads(line)
    do = command.get("do")
    print(f"[worker] {do}", file=sys.stderr, flush=True)
    if do == "echo":
        answer({"ok": True})
    elif do == "error":
        answer({"error": "That mask is empty.", "kind": "user"})
    elif do == "sleep":
        time.sleep(3600)
    elif do == "abort":
        holder = subprocess.Popen([sys.executable, str(Path(__file__).with_name("exit_holder.py")), str(os.getpid()),
                                   str(command.get("linger", 30))], stdout=subprocess.PIPE)
        assert holder.stdout is not None and holder.stdout.readline().strip() == b"attached"
        print(r"RuntimeError: CUDA error: an illegal memory access was encountered at D:\a\build\seedvr2\attn.cu:88",
              file=sys.stderr, flush=True)
        os.abort()
    elif do == "helper-aborts":
        helper = subprocess.Popen([sys.executable, "-c", "import os; os.abort()"], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL)
        answer({"ok": True, "code": helper.wait()})
    elif do == "survive":
        try:
            ctypes.string_at(0)
        except OSError as e:
            answer({"ok": True, "survived": str(e)})
