"""Lets the hub ask a tool for the stacks of its Python threads: before the hub stops a tool that shows no sign of
life (spellcast/toolwatch.py), they are printed into the tool's console, as faulthandler prints them. STDLIB ONLY: it
runs inside the tool venvs, which never have the hub package.

LICENSE OF THIS FILE: MIT (Copyright (c) Spellcast3D's authors; the MIT terms are in LICENSE-MIT.txt beside it),
not AGPL like most of Spellcast3D: it is loaded into the TriFlow process (launchers/triflow_server.py), next to
TriFlow's ADPNCL code.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading

# The Windows event the hub sets to ask (spellcast/winproc.py ask_for_stacks names it the same way)
EVENT = "Local\\spellcast-stacks-{pid}"


def answer_requests() -> None:
    """Print every thread's stack whenever the hub sets the event EVENT (Windows, where the hub watches its tools): a
    thread of this module's answers once Python lets it run (a thread that holds the interpreter in a native call
    keeps it from answering)."""
    if os.name != "nt":
        return
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    k32.CreateEventW.restype = ctypes.c_void_p
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    event = k32.CreateEventW(None, False, False, EVENT.format(pid=os.getpid()))
    if not event:
        return

    def answer() -> None:
        while k32.WaitForSingleObject(event, 0xFFFFFFFF) == 0:
            faulthandler.dump_traceback(sys.stderr, all_threads=True)
            sys.stderr.flush()

    threading.Thread(target=answer, name="spellcast-stacks", daemon=True).start()
