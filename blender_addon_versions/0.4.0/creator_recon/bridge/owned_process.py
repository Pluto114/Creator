"""Windows owned process trees: suspended launch, Job Object, kill on close."""

import ctypes
import os
import subprocess
from ctypes import wintypes as w


class _Limits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                ("flags", w.DWORD), ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t),
                ("active", w.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class _Extended(ctypes.Structure):
    _fields_ = [("basic", _Limits), ("io", ctypes.c_uint64 * 6),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class OwnedProcess:
    """A noninherited job handle owns all descendants until close or host exit."""

    def __init__(self, args, *, cwd, log_path):
        if os.name != "nt":
            raise OSError("OwnedProcess currently requires Windows")
        import _winapi
        import msvcrt

        self.api = _winapi
        self.process = self.job = None
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, argtypes, restype in (
            ("CreateJobObjectW", [ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            ("SetInformationJobObject", [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            ("AssignProcessToJobObject", [w.HANDLE, w.HANDLE], w.BOOL),
            ("TerminateJobObject", [w.HANDLE, w.UINT], w.BOOL),
            ("ResumeThread", [w.HANDLE], w.DWORD),
        ):
            fn = getattr(self.kernel, name)
            fn.argtypes, fn.restype = argtypes, restype
        self.job = self.kernel.CreateJobObjectW(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        thread = None
        try:
            limits = _Extended()
            limits.basic.flags = 0x2000
            self._check(self.kernel.SetInformationJobObject(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
            with open(log_path, "xb") as log, open(os.devnull, "rb") as stdin:
                handles = [msvcrt.get_osfhandle(f.fileno()) for f in (stdin, log)]
                startup = subprocess.STARTUPINFO()
                startup.dwFlags = subprocess.STARTF_USESTDHANDLES | subprocess.STARTF_USESHOWWINDOW
                startup.wShowWindow = 0
                startup.hStdInput, startup.hStdOutput, startup.hStdError = handles[0], handles[1], handles[1]
                startup.lpAttributeList = {"handle_list": handles}
                for handle in handles:
                    os.set_handle_inheritable(handle, True)
                try:
                    self.process, thread, self.pid, _ = _winapi.CreateProcess(
                        None, subprocess.list2cmdline([os.fspath(a) for a in args]), None, None,
                        True, 0x00000004 | 0x08000000, None, os.fspath(cwd), startup)
                finally:
                    for handle in handles:
                        os.set_handle_inheritable(handle, False)
            self._check(self.kernel.AssignProcessToJobObject(self.job, self.process))
            if self.kernel.ResumeThread(thread) == 0xffffffff:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self.process is not None:
                _winapi.TerminateProcess(self.process, 1)
            self.close()
            raise
        finally:
            if thread is not None:
                _winapi.CloseHandle(thread)

    @staticmethod
    def _check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def poll(self):
        if self.api.WaitForSingleObject(self.process, 0) == 258:
            return None
        return self.api.GetExitCodeProcess(self.process)

    def wait(self, timeout=10):
        if self.api.WaitForSingleObject(self.process, int(timeout * 1000)) == 258:
            raise TimeoutError("Owned process has not exited")
        return self.api.GetExitCodeProcess(self.process)

    def terminate(self):
        self._check(self.kernel.TerminateJobObject(self.job, 1))
        self.wait()

    def close(self):
        if self.job is not None:
            self.api.CloseHandle(self.job)
            self.job = None
        if self.process is not None:
            self.api.CloseHandle(self.process)
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
