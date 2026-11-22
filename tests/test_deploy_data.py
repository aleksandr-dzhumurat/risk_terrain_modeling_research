import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipelines.chicago.versions import hashes, write_json
from ops.deploy_data import deploy, gold_plan, install_gold, remote_path


class DeployTests(unittest.TestCase):
    def snapshot(self, parent, version):
        root=parent/'versions/gold'/version
        (root/'data').mkdir(parents=True)
        (root/'data/model.parquet').write_bytes(version.encode())
        write_json(root/'manifest.json',{'layer':'gold','version':version,'status':'complete','outputs':hashes(root/'data')})
        return root

    def test_only_active_gold_is_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'chicago';root.mkdir()
            self.snapshot(root,'old');active=self.snapshot(root,'new')
            (root/'gold').symlink_to('versions/gold/new/data')
            plan=gold_plan(root,'project/data/chicago')
            self.assertEqual(len(plan),1)
            self.assertEqual(plan[0]['version'],'new')
            self.assertEqual(plan[0]['snapshot'],active.resolve())

    def test_remote_install_removes_gold_history_but_not_silver_or_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';parent=root/'chicago';parent.mkdir(parents=True)
            self.snapshot(parent,'old');(parent/'gold').symlink_to('versions/gold/old/data')
            for name in ('silver','results'):
                (parent/name).mkdir();(parent/name/'keep').write_text('keep')
            stage_name='.deploy-gold-'+'1'*32
            stage=parent/stage_name;stage.mkdir()
            (stage/'data').mkdir();(stage/'data/latest').write_text('new')
            write_json(stage/'manifest.json',{'version':'new'})
            # Run precisely the standalone source transmitted to the VM.
            ns={};exec(inspect.getsource(install_gold),ns)
            ns['install_gold'](str(parent),stage_name,'new',hashes(stage/'data'),str(root))
            self.assertEqual((parent/'gold/latest').read_text(),'new')
            self.assertTrue((parent/'gold').is_symlink())
            self.assertEqual([p.name for p in (parent/'versions/gold').iterdir()],['new'])
            self.assertTrue((parent/'silver/keep').exists())
            self.assertTrue((parent/'results/keep').exists())

    def test_legacy_gold_is_replaced_even_when_remote_is_newer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';parent=root/'lima';(parent/'gold').mkdir(parents=True)
            (parent/'gold/obsolete').write_text('old')
            stage_name='.deploy-gold-'+'2'*32
            stage=parent/stage_name;(stage/'data').mkdir(parents=True)
            (stage/'data/current').write_text('latest')
            install_gold(str(parent),stage_name,None,hashes(stage/'data'),str(root))
            self.assertFalse((parent/'gold/obsolete').exists())
            self.assertEqual((parent/'gold/current').read_text(),'latest')

    def test_bad_upload_keeps_old_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';parent=root/'chicago';(parent/'gold').mkdir(parents=True)
            (parent/'gold/keep').write_text('old')
            stage_name='.deploy-gold-'+'3'*32
            stage=parent/stage_name;(stage/'data').mkdir(parents=True)
            (stage/'data/current').write_text('corrupt')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                install_gold(str(parent),stage_name,None,{'current':'wrong'},str(root))
            self.assertTrue((parent/'gold/keep').exists())

    def test_old_gold_symlink_does_not_delete_its_external_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';parent=root/'chicago';parent.mkdir(parents=True)
            external=Path(tmp)/'outside';external.mkdir();(external/'keep').write_text('keep')
            (parent/'gold').symlink_to(external)
            stage_name='.deploy-gold-'+'4'*32
            stage=parent/stage_name;(stage/'data').mkdir(parents=True)
            (stage/'data/current').write_text('new')
            install_gold(str(parent),stage_name,None,hashes(stage/'data'),str(root))
            self.assertTrue((external/'keep').exists())

    def test_rsync_update_is_not_used_for_gold_and_history_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'chicago';(root/'gold').mkdir(parents=True)
            (root/'gold/current').write_text('new')
            with patch('ops.deploy_data.subprocess.run') as run:
                deploy(root,'project/data/chicago','ubuntu@host','ssh')
            commands=[c.args[0] for c in run.call_args_list]
            rsync=[c for c in commands if c[0]=='rsync']
            self.assertIn('--update',rsync[0]);self.assertIn('--exclude=gold',rsync[0])
            self.assertNotIn('--update',rsync[1])
            self.assertIn('--copy-links',rsync[1])

    def test_path_traversal_and_empty_gold_rejected(self):
        for p in ('/', 'project', 'project/data/../outside', '/project/data'):
            with self.assertRaises(ValueError):remote_path(p)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'gold').mkdir()
            with self.assertRaisesRegex(ValueError,'empty'):
                gold_plan(root,'project/data/chicago')

    def test_dry_run_makes_no_remote_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'gold').mkdir();(root/'gold/a').write_text('a')
            with patch('ops.deploy_data.subprocess.run') as run,patch('builtins.print'):
                deploy(root,'project/data/chicago','ubuntu@host','ssh',dry_run=True)
                run.assert_not_called()


if __name__=='__main__':unittest.main()
