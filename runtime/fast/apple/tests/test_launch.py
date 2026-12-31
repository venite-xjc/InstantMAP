"""Check platform selection without connecting to a server or opening a browser."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class Launch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="InstantMAP launcher ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("bin/instantmap", "scripts/env.sh", "Start InstantMAP.command"):
            dest = self.root / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / name, dest)
        # Simulate a closed desktop port. Log the final interpreter arguments.
        for name, body in (
            ("python3", 'if [ "$1" = - ]; then exit 1; fi\nprintf "%s\\n" "$@"'),
            ("uname", 'if [ "$1" = -m ]; then echo "$ARCH"; else echo "$SYSTEM"; fi'),
        ):
            tool = self.root / "bin" / name
            tool.write_text("#!/bin/sh\n" + body + "\n")
            tool.chmod(0o700)

    def launch(self, *args, system="Darwin", arch="arm64", ssh=""):
        env = dict(PATH=f"{self.root}/bin:/usr/bin:/bin", HOME=str(self.root),
                   SYSTEM=system, ARCH=arch, IMAP_SSH=ssh)
        cmd = [self.root / "bin/instantmap", *args] if args else [self.root / "Start InstantMAP.command"]
        return subprocess.check_output(cmd, env=env, text=True).splitlines()

    def test_local_mac(self):
        for args in ((), ("gs", "-i", "my photos", "-o", "my result")):
            call = self.launch(*args)
            self.assertEqual(Path(call[1]), self.root.resolve() / "runtime/fast/apple/launch.py")
            if args:
                self.assertEqual(call[2:], list(args))
            else:
                self.assertEqual(call[2], "serve")

    def test_explicit_ssh(self):
        for call in (self.launch(ssh="test-host"), self.launch("connect", "test-host")):
            self.assertEqual(call[1:5], ["-m", "instantmap", "connect", "test-host"])

    def test_other_hosts(self):
        for system, arch in (("Linux", "x86_64"), ("Linux", "arm64"), ("Darwin", "x86_64")):
            call = self.launch("doctor", system=system, arch=arch)
            self.assertEqual(call[1:], ["-m", "instantmap", "doctor"])
