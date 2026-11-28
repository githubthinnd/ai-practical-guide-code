"""The memo cache must not mix results computed on different platforms (aiguide/memo.py)."""
import unittest
from unittest import mock

from aiguide import memo


class TestEnvKey(unittest.TestCase):
    def key(self, system, machine):
        with mock.patch("platform.system", return_value=system), mock.patch("platform.machine", return_value=machine):
            return memo._env_key.__wrapped__()

    def test_key_depends_on_os_and_cpu(self):
        mac = self.key("Darwin", "arm64")
        self.assertNotEqual(mac, self.key("Linux", "arm64"))
        self.assertNotEqual(mac, self.key("Darwin", "x86_64"))
        self.assertEqual(mac, self.key("Darwin", "arm64"))


if __name__ == "__main__":
    unittest.main()
