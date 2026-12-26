"""Run a built-in Pilot-only strategy with no access to local files after startup."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import sys


def deny_file_access() -> None:
    """Linux x86-64 Landlock ABI 1+. Inherit only the three stdio streams."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("the production blind worker requires x86-64 Linux Landlock")
    libc = ctypes.CDLL(None, use_errno=True)
    create_ruleset, restrict_self = 444, 446
    abi = libc.syscall(create_ruleset, ctypes.c_void_p(), 0, 1)
    if abi < 1:
        # Some container runtimes seccomp the Landlock syscall (ENOSYS). Fall
        # back to a real privilege drop: the worker runs as nobody and cannot
        # traverse /root, where evaluator-only artifacts are kept 0700/0600.
        if ctypes.get_errno() in (errno.ENOSYS, errno.EPERM) and os.geteuid() == 0:
            import pwd
            nobody = pwd.getpwnam("nobody")
            os.setgroups([])
            os.setgid(nobody.pw_gid)
            os.setuid(nobody.pw_uid)
            os.chdir("/")
            return
        raise OSError(ctypes.get_errno(), "cannot query Landlock ABI")
    # Deny the thirteen filesystem rights of ABI 1 with an empty ruleset.
    ruleset = ctypes.c_uint64((1 << 13) - 1)
    fd = libc.syscall(create_ruleset, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "cannot create Landlock ruleset")
    try:
        if libc.prctl(38, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot set no_new_privs")
        if libc.syscall(restrict_self, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot enforce Landlock ruleset")
    finally:
        os.close(fd)


def probe_paths(paths: list[str]) -> dict[str, str]:
    """Probe evaluator-owned canaries known to be readable before restriction."""
    result = {}
    for path in paths:
        try:
            with open(path, "rb") as stream:
                stream.read(1)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM):
                raise
            result[path] = "denied"
        else:
            raise RuntimeError("blind worker could open an evaluator-only file")
    return result


def main() -> int:
    from .locks import canonical_json

    operation, = sys.argv[1:]
    if operation == "plan":
        from .eval.analysis import AnalysisSettings, commit_panel
        from .scoring import ScoreRow
    elif operation == "triage":
        from .eval import triage
    elif operation != "probe":
        raise ValueError(f"unknown blind worker operation: {operation}")
    deny_file_access()
    payload = json.load(sys.stdin)
    if operation == "probe":
        result = probe_paths(payload)
    elif operation == "plan":
        result = commit_panel(
            payload["pilot_view"],
            {key: ScoreRow(**row) for key, row in payload["scores"].items()},
            model_id=payload["model_id"],
            settings=AnalysisSettings(**payload["settings"]),
        )
    else:
        result = triage.plan_validation_payload(payload)
    sys.stdout.write(canonical_json(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
