import contextlib
import io
import unittest
from unittest.mock import patch

from ops import deploy_trajectories


class DeploymentSelectionTests(unittest.TestCase):
    def test_all_regions_can_be_planned_without_transfer(self):
        with (patch.object(deploy_trajectories, "bundle_files", return_value={}) as plan,
              patch.object(deploy_trajectories, "deploy") as deploy,
              contextlib.redirect_stdout(io.StringIO())):
            deploy_trajectories.main(["--bundle", "both", "--region", "all", "--all-layers"])
        plan.assert_called_once_with(deploy_trajectories.ROOT, "v1", ["porto", "beijing"], True, False, None)
        deploy.assert_not_called()

    def test_peking_transfer_requires_confirmation_before_ssh(self):
        with (patch.object(deploy_trajectories, "deploy") as deploy,
              contextlib.redirect_stderr(io.StringIO()) as stderr,
              self.assertRaises(SystemExit) as err):
            deploy_trajectories.main(["--bundle", "both", "--region", "all", "--apply"])
        self.assertEqual(err.exception.code, 2)
        self.assertIn("--tdrive-transfer-authorized", stderr.getvalue())
        deploy.assert_not_called()
