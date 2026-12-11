"""Holds a process at its end for a while, as a driver tearing down a faulted graphics-card context does (Windows only;
stdlib): python exit_holder.py PID SECONDS. It attaches to PID as its debugger, says "attached" on stdout, and when
the process ends keeps it from ending for SECONDS: Windows has set its exit status by then, while the process is not
gone. Every other event of the process goes on as if no debugger were there."""

from __future__ import annotations

import ctypes
import sys

DBG_CONTINUE, DBG_EXCEPTION_NOT_HANDLED = 0x00010002, 0x80010001
EXCEPTION_DEBUG_EVENT, EXIT_PROCESS_DEBUG_EVENT, BREAKPOINT = 1, 5, 0x80000003


def main() -> None:
    pid, seconds = int(sys.argv[1]), float(sys.argv[2])
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not k32.DebugActiveProcess(pid):
        raise SystemExit(f"cannot attach to {pid}: error {ctypes.get_last_error()}")
    k32.DebugSetProcessKillOnExit(False)
    print("attached", flush=True)
    event = (ctypes.c_ubyte * 256)()        # DEBUG_EVENT: code, process, thread, then the event's own record
    while k32.WaitForDebugEvent(ctypes.byref(event), 0xFFFFFFFF):
        code, process, thread = (int.from_bytes(bytes(event[i:i + 4]), "little") for i in (0, 4, 8))
        status = DBG_CONTINUE
        # A breakpoint is passed over: Windows raises one as a debugger attaches, and abort() raises one for a
        # debugger, then goes on to end the process. Any other exception is the process's own to handle.
        if code == EXCEPTION_DEBUG_EVENT and int.from_bytes(bytes(event[16:20]), "little") != BREAKPOINT:
            status = DBG_EXCEPTION_NOT_HANDLED
        if code == EXIT_PROCESS_DEBUG_EVENT:
            k32.Sleep(int(seconds * 1000))
        k32.ContinueDebugEvent(process, thread, status)
        if code == EXIT_PROCESS_DEBUG_EVENT:
            return


if __name__ == "__main__":
    main()
