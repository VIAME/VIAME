"""The DEIMv2 trainer fetches a missing seed_model from its fallback URL, the
way the training configs work without the DEIMv2 add-on installed."""
import ast
import os
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[3]
ROOT = SOURCE / 'library/object_detectors/deimv2'


def load_resolver(downloads):
    tree = ast.parse((ROOT / 'deimv2_trainer.py').read_text())
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == 'resolve_deimv2_seed')

    def fake_download(url, seed_path, cache_dir=None, tag=None):
        downloads.append((url, seed_path, cache_dir, tag))
        return '/fetched/' + os.path.basename(seed_path)

    namespace = {'os': os, 'download_rfdetr_seed': fake_download}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'deimv2_trainer.py', 'exec'), namespace)
    return namespace['resolve_deimv2_seed']


def test_present_or_empty_seed_is_used_as_is(tmp_path):
    downloads = []
    resolve = load_resolver(downloads)
    seed = tmp_path / 'deimv2.safetensors'
    seed.write_bytes(b'weights')
    assert resolve(str(seed), 'https://example.org/model.safetensors') == str(seed)
    assert resolve('', 'https://example.org/model.safetensors') == ''
    assert resolve('  ', '') == ''
    assert downloads == []


def test_missing_seed_is_fetched_from_the_fallback_url(tmp_path):
    downloads = []
    resolve = load_resolver(downloads)
    seed = str(tmp_path / 'models' / 'deimv2_dinov3_x_coco.safetensors')
    url = 'https://huggingface.co/Intellindust/DEIMv2_DINOv3_X_COCO/resolve/main/model.safetensors'
    assert resolve(seed, url) == '/fetched/deimv2_dinov3_x_coco.safetensors'
    (got_url, got_seed, cache_dir, tag) = downloads[0]
    assert (got_url, got_seed, tag) == (url, seed, 'DEIMv2Trainer')
    assert cache_dir.endswith(os.path.join('.cache', 'viame', 'deimv2'))


@pytest.mark.parametrize('fallback', ['', 'false', 'True', None])
def test_missing_seed_without_a_url_fails(tmp_path, fallback):
    resolve = load_resolver([])
    with pytest.raises(RuntimeError, match='DEIMv2 add-on'):
        resolve(str(tmp_path / 'missing.safetensors'), fallback)


def test_training_config_points_at_the_add_on_copy_with_a_url_fallback():
    conf = (SOURCE / 'configs/pipelines/train_detector_deimv2_x_1024.conf').read_text()
    assert 'relativepath deimv2:seed_model = models/deimv2_dinov3_x_coco.safetensors' in conf
    assert 'deimv2:seed_model_url_fallback = https://' in conf
