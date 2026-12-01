"""The process loop enforces current disk space without hourly reaction delay."""
import subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import run_qwen3_4b as suite

class DiskMonitorTests(unittest.TestCase):
    def execute(self,free):
        runner=suite.Runner.__new__(suite.Runner);runner.state={'completed':[]};runner.save=Mock()
        proc=Mock(pid=123);proc.wait.side_effect=[subprocess.TimeoutExpired('job',15),0]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(suite,'W',Path(directory)),patch.object(suite.threading,'Thread'),\
                 patch.object(suite.subprocess,'Popen',return_value=proc),\
                 patch.object(suite.shutil,'disk_usage',side_effect=[SimpleNamespace(free=x*1024**3) for x in free]),\
                 patch.object(suite,'terminate_stage_session') as terminate:
                try:runner.stage('job',['unused'],{},interval=3600)
                except RuntimeError:
                    self.assertTrue(terminate.called);raise
        return proc,runner

    def test_live_low_space_stops_after_short_poll(self):
        with self.assertRaisesRegex(RuntimeError,'currently 79.00'):
            self.execute([147,79])

    def test_safe_space_completes_with_short_process_polls(self):
        proc,runner=self.execute([147,146])
        self.assertIn('job',runner.state['completed'])
        self.assertTrue(all(c.kwargs['timeout']<=15 for c in proc.wait.call_args_list))

if __name__=='__main__':unittest.main()
