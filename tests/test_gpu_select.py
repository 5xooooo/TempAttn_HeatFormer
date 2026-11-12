import os
import subprocess
import sys
import unittest

import common  # noqa: F401  (sets sys.path)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNIPPET = ("import os; from lib.utils.gpu import select_gpu; "
           "g = {gpu}; print(select_gpu(g), os.environ['CUDA_DEVICE_ORDER'])")


def run(gpu, visible):
    """select_gpu(gpu) in a fresh process; visible=None leaves CUDA_VISIBLE_DEVICES unset."""
    env = {k: v for k, v in os.environ.items() if k not in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')}
    if visible is not None:
        env['CUDA_VISIBLE_DEVICES'] = visible
    return subprocess.run([sys.executable, '-c', SNIPPET.format(gpu=gpu)], cwd=REPO, env=env,
                          capture_output=True, text=True)


class SelectGpuTest(unittest.TestCase):
    def test_refuses_when_no_gpu_is_chosen(self):
        for visible in (None, ''):
            r = run(None, visible)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('No GPU selected', r.stderr)

    def test_gpu_argument(self):
        r = run(3, None)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ['3', 'PCI_BUS_ID'])

    def test_environment_variable(self):
        r = run(None, '2')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ['2', 'PCI_BUS_ID'])

    def test_gpu_argument_wins_over_environment(self):
        r = run(1, '2')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split()[0], '1')


if __name__ == '__main__':
    unittest.main()
