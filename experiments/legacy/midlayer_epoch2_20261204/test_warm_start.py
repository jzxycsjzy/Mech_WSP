"""Tiny real torch/checkpoint tests. No CUDA, model downloads, LLM or network calls."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import warm_start

HAS_TORCH = importlib.util.find_spec('torch') is not None
SOURCE = Path(__file__).resolve().parent.parent / 'midlayer_lrp_study_20261202/code'


@unittest.skipUnless(HAS_TORCH, 'requires CPU torch and the frozen runtime dependencies')
class WarmStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SOURCE / 'src'))
        from lrp_editing.evolution.upstream import activate
        activate(SOURCE / 'external/AutoSaddler')
        import torch
        from lrp_editing.config import WeightConfig
        from lrp_editing.evolution.space import EvolutionWeightStore, WeightSpace
        from autosaddler.v2.core.domain import ChangeSummary
        cls.torch, cls.WeightConfig = torch, WeightConfig
        cls.Store, cls.Space = EvolutionWeightStore, WeightSpace
        cls.ChangeSummary = ChangeSummary

    def make_host(self, directory, allowed_layers=(0, 1)):
        torch = self.torch
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 1, bias=False),
                                           torch.nn.Linear(2, 1, bias=False)])
        with torch.no_grad():
            model.layers[0].weight.fill_(1)
            model.layers[1].weight.fill_(2)
        backend = SimpleNamespace(model=model, reload_weights=lambda revision: None)
        weights = self.Store(model, 'tiny-e2-fixture', directory / 'runtime',
                             self.WeightConfig(allowed_layers=allowed_layers, edit_policy='unrestricted'))
        space = self.Space(weights, backend, directory)
        return SimpleNamespace(weights=weights, backend=backend, space=space,
                               seed_id=space.seed().candidate_id,
                               store=SimpleNamespace(run_dir=directory))

    def setUp(self):
        scratch = Path(__file__).resolve().parent / 'test-scratch'
        scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temporary.name)
        self.source = self.make_host(self.root / 'e1')
        self.base_id = self.source.seed_id
        self.base_fingerprint = self.source.weights.base_fingerprint
        self.source.weights.edit_weight('layers.0.weight', 'set', 3., 'E1 selected edit')
        self.e1 = self.source.space._publish(self.source.space.capture(),
                                            parent_ids=(self.base_id,),
                                            change=self.ChangeSummary(('layers.0.weight',), 1, 0))
        self.checkpoint = Path(self.source.space.export_selected(self.e1.candidate_id)['checkpoint'])
        self.target = self.make_host(self.root / 'e2')

    def tearDown(self):
        # Windows immutable fixture candidate files need their read-only bit cleared.
        for path in self.root.rglob('*'):
            if path.is_file():
                path.chmod(0o666)
        self.temporary.cleanup()

    def install(self):
        return warm_start.install_seed(self.target, self.checkpoint, self.e1.candidate_id)

    def test_seed_loads_selected_e1_overlay_and_retains_original_base(self):
        self.install()
        self.assertEqual(self.target.seed_id, self.e1.candidate_id)
        self.assertEqual(self.target.space.seed().candidate_id, self.e1.candidate_id)
        self.assertEqual(self.target.space.seed().parent_ids, ())
        self.assertEqual(self.target.original_seed_id, self.base_id)
        self.assertEqual(self.target.weights.base_fingerprint, self.base_fingerprint)
        self.assertEqual(self.target.weights.parameters['layers.0.weight'].tolist(), [[3., 3.]])
        self.assertEqual(self.target.weights.originals['layers.0.weight'].tolist(), [[1., 1.]])
        self.target.space.checkout(self.target.seed_id)
        self.assertEqual(self.target.weights.parameters['layers.0.weight'].tolist(), [[3., 3.]])

    def test_e2_export_contains_e1_and_e2_edits_relative_to_original(self):
        self.install()
        self.target.weights.edit_weight('layers.1.weight', 'set', 4., 'E2 new edit')
        child = self.target.space._publish(self.target.space.capture(),
                                           parent_ids=(self.target.seed_id,),
                                           change=self.ChangeSummary(('layers.1.weight',), 1, 0))
        checkpoint = self.target.space.export_selected(child.candidate_id)
        manifest = json.loads((Path(checkpoint['checkpoint']) / 'manifest.json').read_text())
        self.assertEqual(set(manifest['edited_weights']), {'layers.0.weight', 'layers.1.weight'})
        self.assertEqual(manifest['base_fingerprint'], self.base_fingerprint)
        reload_host = self.make_host(self.root / 'reload')
        reload_host.weights.load_checkpoint(Path(checkpoint['checkpoint']))
        self.assertEqual(reload_host.weights.parameters['layers.0.weight'].tolist(), [[3., 3.]])
        self.assertEqual(reload_host.weights.parameters['layers.1.weight'].tolist(), [[4., 4.]])

    def test_capture_does_not_resurrect_e1_overlay_after_reset_to_global_base(self):
        self.install()
        self.target.weights.reset('layers.0.weight')
        self.assertEqual(self.target.space.capture()['layers.0.weight'], 'base')
        self.target.space.checkout(self.target.seed_id)
        self.assertEqual(self.target.weights.parameters['layers.0.weight'].tolist(), [[3., 3.]])

    def test_wrong_selected_identity_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'candidate'):
            warm_start.install_seed(self.target, self.checkpoint, self.base_id)

    def test_changed_checkpoint_or_forbidden_layer_is_rejected(self):
        restricted = self.make_host(self.root / 'restricted', allowed_layers=(1,))
        with self.assertRaises(ValueError):
            warm_start.install_seed(restricted, self.checkpoint, self.e1.candidate_id)
        manifest_path = self.checkpoint / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['base_fingerprint'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'base weights'):
            self.install()


if __name__ == '__main__':
    unittest.main()
