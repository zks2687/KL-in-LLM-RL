import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from methods_experiment_document import nested_metrics


class AccuracyTests(unittest.TestCase):
    def test_pass_one_uses_all_samples_and_is_distinct_from_pass_eight(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            records=[]
            for index,values in enumerate(([0]*8+[1]+[0]*7,[1]*16)):
                records.append(dict(dataset='example',row_index=index,num_rollouts=16,
                    rollouts=[{'correct':value} for value in values],correct_count=sum(values),
                    ground_truth='1',formatted_prompt=str(index)))
            (folder/'results.jsonl').write_text('\n'.join(json.dumps(row) for row in records))
            with patch('methods_experiment_document.EXPECTED',{'example':2}):
                result=nested_metrics(folder)
            self.assertEqual(result['pass_at_1'],17/32)
            self.assertEqual(result['mean_at_16'],result['pass_at_1'])
            self.assertEqual(result['first_sample_accuracy'],.5)
            self.assertEqual(result['pass_at_8'],.5)
            self.assertEqual(result['pass_at_16'],1)
            self.assertEqual(result['datasets'][0]['pass_at_1'],17/32)


if __name__=='__main__': unittest.main()
