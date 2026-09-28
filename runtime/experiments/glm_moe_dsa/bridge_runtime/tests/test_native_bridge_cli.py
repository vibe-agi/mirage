"""Native acceptance CLI must reject bad inputs before opening a CUDA context."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("BRIDGE_NATIVE_TEST_BINARY"), "native target required")
class NativeBridgeCliTest(unittest.TestCase):
    def invoke(self, *arguments):
        return subprocess.run(
            [os.environ["BRIDGE_NATIVE_TEST_BINARY"], *map(str, arguments)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    def test_usage_without_cuda(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("FIXTURE", result.stderr)

    def test_wrong_fixture_hash_is_rejected_before_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "receipt.json").write_text("{}\n")
            result = self.invoke(
                root, "0" * 64, root / "missing-plan", "1" * 64, "2" * 64,
                root / "missing-activation", root / "missing-routed",
                root / "missing-w13", root / "missing-w2", root / "result",
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("fixture canonical receipt hash differs", result.stderr)
            self.assertFalse((root / "result" / "receipt.json").exists())

    @unittest.skipUnless(os.name == "posix", "raw argv bytes require POSIX")
    def test_invalid_utf8_hash_returns_json_failure_without_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "receipt.json").write_text("{}\n")
            result = self.invoke(
                root, os.fsdecode(b"\xff"), root / "missing-plan", "1" * 64, "2" * 64,
                root / "missing-activation", root / "missing-routed",
                root / "missing-w13", root / "missing-w2", root / "result",
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIs(json.loads(result.stderr)["passed"], False)
            self.assertFalse((root / "result" / "receipt.json").exists())


DIRECTORY_FSYNC_FAILURE_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static atomic_int close_directory_fd = -1;

int fsync(int fd) {
    static atomic_uint directory_syncs;
    struct stat info;
    const unsigned int count = fstat(fd, &info) == 0 && S_ISDIR(info.st_mode)
        ? atomic_fetch_add_explicit(&directory_syncs, 1, memory_order_relaxed) + 1
        : 0;
    const char* fault = getenv("BRIDGE_TEST_DIRECTORY_FAILURE");
    if (fault != 0 &&
        ((count == 1 && strcmp(fault, "fsync-1") == 0) ||
         (count == 2 && strcmp(fault, "fsync-2") == 0))) {
        errno = EIO;
        return -1;
    }
    int (*next_fsync)(int) = (int (*)(int))dlsym(RTLD_NEXT, "fsync");
    if (next_fsync == 0) {
        errno = ENOSYS;
        return -1;
    }
    const int result = next_fsync(fd);
    if (result == 0 && count == 1 && fault != 0 && strcmp(fault, "close") == 0) {
        atomic_store_explicit(&close_directory_fd, fd, memory_order_relaxed);
    }
    return result;
}

int close(int fd) {
    int (*next_close)(int) = (int (*)(int))dlsym(RTLD_NEXT, "close");
    if (next_close == 0) {
        errno = ENOSYS;
        return -1;
    }
    int expected = fd;
    const int inject = atomic_compare_exchange_strong_explicit(
        &close_directory_fd, &expected, -1, memory_order_relaxed, memory_order_relaxed);
    const int result = next_close(fd);
    if (result == 0 && inject) {
        errno = EIO;
        return -1;
    }
    return result;
}
"""


@unittest.skipUnless(
    os.environ.get("BRIDGE_NATIVE_TEST_BINARY")
    and os.environ.get("BRIDGE_NATIVE_TEST_ARGUMENTS_JSON"),
    "real native Bridge inputs required",
)
class NativeBridgeIntegrationTest(unittest.TestCase):
    artifacts = {
        "route_ids": ("ids", 32),
        "route_weights": ("weights", 32),
        "routed": ("routed", 12288),
        "shared": ("shared", 12288),
        "combined": ("combined", 12288),
    }

    def invoke(self, output, extra_env=None):
        arguments = json.loads(os.environ["BRIDGE_NATIVE_TEST_ARGUMENTS_JSON"])
        self.assertIsInstance(arguments, list)
        self.assertEqual(len(arguments), 9, "expected inputs without NEW_OUTPUT_DIR")
        self.assertTrue(all(isinstance(value, str) and value for value in arguments))
        return subprocess.run(
            [os.environ["BRIDGE_NATIVE_TEST_BINARY"], *arguments, str(output)],
            env={**os.environ, **(extra_env or {})},
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )

    def assert_complete_raw_outputs(self, output):
        expected = {
            f"step-{step}-{suffix}.raw": size
            for step in range(3)
            for suffix, size in self.artifacts.values()
        }
        self.assertEqual({path.name for path in output.glob("*.raw")}, set(expected))
        for name, size in expected.items():
            with self.subTest(artifact=name):
                path = output / name
                self.assertFalse(path.is_symlink())
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_size, size)

    @unittest.skipUnless(sys.platform.startswith("linux"), "LD_PRELOAD requires Linux")
    def test_directory_fsync_failure_preserves_raw_without_success_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fail_directory_fsync.c"
            library = root / "fail_directory_fsync.so"
            source.write_text(DIRECTORY_FSYNC_FAILURE_SOURCE, encoding="utf-8")
            compiled = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                 str(source), "-o", str(library), "-ldl"],
                text=True, capture_output=True, timeout=60, check=False,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            preload = " ".join(filter(None, [os.environ.get("LD_PRELOAD"), str(library)]))
            for fault in ("fsync-1", "fsync-2", "close"):
                with self.subTest(fault=fault):
                    output = root / f"result-{fault}"
                    result = self.invoke(output, {
                        "LD_PRELOAD": preload, "BRIDGE_TEST_DIRECTORY_FAILURE": fault,
                    })
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    failure = json.loads(result.stderr)
                    self.assertIs(failure["passed"], False)
                    self.assertIn("sync", failure.get("publication_error", failure.get("error", "")))
                    self.assertFalse(os.path.lexists(output / "receipt.json"))
                    self.assert_complete_raw_outputs(output)

    def test_success_receipt_binds_all_completed_raw_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            result = self.invoke(output)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipt_path = output / "receipt.json"
            self.assertFalse(receipt_path.is_symlink())
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertIs(receipt["passed"], True)
            self.assertEqual(json.loads(result.stdout), receipt)
            self.assertEqual(len(receipt["steps"]), 3)
            self.assert_complete_raw_outputs(output)
            for index, step in enumerate(receipt["steps"]):
                self.assertEqual(set(step["artifacts"]), set(self.artifacts))
                for key, (suffix, size) in self.artifacts.items():
                    with self.subTest(step=index, artifact=key):
                        artifact = step["artifacts"][key]
                        self.assertEqual(artifact["file"], f"step-{index}-{suffix}.raw")
                        payload = (output / artifact["file"]).read_bytes()
                        self.assertEqual(artifact["bytes"], size)
                        self.assertEqual(artifact["sha256"], hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()
