import importlib.util
from pathlib import Path
import tempfile
import unittest
import urllib.error

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/medthink_vlm_confidence_full.py'
spec = importlib.util.spec_from_file_location('full_vlm_confidence', SCRIPT)
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)


class FullSplitTests(unittest.TestCase):
    def test_self_report_keeps_original_prompt_and_accepts_explicit_fields(self):
        class Provider:
            def complete(self, history, **options):
                self.history, self.options = history, options
                return {'choice': {'finish_reason': 'stop', 'message': {'content':
                    '{"assessment":{"probability_correct":"0.7","evidence_sufficiency":6},"extra":"ok"}'}}}
        provider = Provider(); context = [{'role': 'user', 'content': 'history + images'}]
        result = full.robust_self_assess(3, 'diagnosis', context, provider)
        self.assertEqual(provider.history, context+[{'role': 'user', 'content': full.B.SELF_PROMPT+'"diagnosis"'}])
        self.assertEqual(provider.options['label'], 'confidence/3/self')
        self.assertEqual(result['probability_correct'], .7)

    def test_transport_failure_is_not_a_medical_missing_value(self):
        def fail(): raise urllib.error.URLError('connection lost')
        with self.assertRaises(full.InfrastructureFailure): full.guarded_safe(fail)

    def test_generated_invalid_answer_is_preserved_without_rejection_sampling(self):
        calls = []
        def invalid():
            calls.append(1)
            raise ValueError('No final content')
        result = full.guarded_safe(invalid)
        self.assertEqual(result['status'], 'measurement_failed')
        self.assertEqual(len(calls), 1)

    def test_hardlink_dedup_preserves_all_paths_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root/'provider/signature/response.json'
            equal = canonical.parent/'attempt-01/response.json'
            different = canonical.parent/'attempt-02/response.json'
            for path in [canonical, equal, different]: path.parent.mkdir(parents=True, exist_ok=True)
            canonical.write_bytes(b'{"raw":"unchanged"}')
            equal.write_bytes(canonical.read_bytes()); different.write_bytes(b'{"other":"preserved"}')
            self.assertEqual(full.deduplicate_response_copies(root), len(canonical.read_bytes()))
            self.assertEqual(equal.read_bytes(), canonical.read_bytes())
            self.assertEqual(equal.stat().st_ino, canonical.stat().st_ino)
            self.assertNotEqual(different.stat().st_ino, canonical.stat().st_ino)
            self.assertEqual(full.deduplicate_response_copies(root), 0)

    def test_dynamic_total_and_latest_quadrant_rules_in_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full.B.save(root/'plan.json', {'expected_cases': 720})
            full.B.save(root/'protocol.json', {})
            full.B.save(root/'inputs/cases.json', [])
            summary = full.publish(root, [], 'prepared')
            self.assertEqual(summary['expected_cases'], 720)
            self.assertEqual(summary['expected_answers'], 5760)
            self.assertEqual(summary['quadrant_rule_version'], 'minmax_median_available_v1')
            html = (root/'report.html').read_text()
            self.assertIn('/720病例', html)
            self.assertIn('/5760回答', html)
            self.assertNotIn('/50病例', html)
            self.assertEqual(len(full.B.read(root/'metric_quadrant_tables.json')['tables']), 13)


if __name__ == '__main__': unittest.main()
