"""Diagnostic synthetic CUDA forward for the exact WAM1 slim checkpoint."""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from deployment.model_server.server_policy import load_policy_from_checkpoint


SOURCE = Path('/data/models/AcrossWAM2.0/pytorch_model.pt')
BUNDLE = Path('/tmp/wam1_slim_loader_check_20261023')
DIAGNOSTIC = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/wam1_candidate_runtime_bundle_20261022')
RECEIPT = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/wam1_exact_slim_gpu6_tenstep_20261024.json')
EXPECTED_WEIGHT_SHA = '02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578'
EXPECTED_MAIN_MAPPER_SHA = 'e5e8a780529683883d4e3c52f8c75681307efce9e6f4d95856bdaa425984773e'
EXPECTED_DIAGNOSTIC_MAPPER_SHA = 'cd94f5a6f3c0a881a52708c7e11c430abd611186c1d652184ca508faaf0a1db9'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    assert sha(SOURCE) == EXPECTED_WEIGHT_SHA
    assert (BUNDLE / 'checkpoints/pytorch_model.pt').resolve() == SOURCE
    main_mapper = Path('/data/models/AcrossWAM2.0/starVLA/model/framework/latent_world/runtime/output_mapper.py')
    mapper = DIAGNOSTIC / 'diagnostic_output_mapper_bf16.py'
    assert sha(main_mapper) == EXPECTED_MAIN_MAPPER_SHA
    assert sha(mapper) == EXPECTED_DIAGNOSTIC_MAPPER_SHA
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.manual_seed(20261024)
    started = time.perf_counter()
    policy = load_policy_from_checkpoint(str(BUNDLE / 'checkpoints/pytorch_model.pt'), use_bf16=True, device='cuda:0')
    load_seconds = time.perf_counter() - started

    from starVLA.model.framework.latent_world.runtime import runner as lawam_runner

    spec = importlib.util.spec_from_file_location('diagnostic_output_mapper_bf16', mapper)
    assert spec is not None and spec.loader is not None
    diagnostic_mapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostic_mapper)
    lawam_runner.map_policy_infer_output = diagnostic_mapper.map_policy_infer_output
    sample = {
        'primary_image': [np.zeros((256, 256, 3), dtype=np.uint8)],
        'lang': 'put the bowl on the plate',
        'state': [0.0] * 7,
        'embodiment_id': 25,
        'action_hz': 20.0,
    }
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = policy.predict_action([sample], num_inference_steps=10)
    torch.cuda.synchronize()
    query_seconds = time.perf_counter() - started
    actions = result['normalized_actions']
    assert actions.shape == (1, 8, 32), actions.shape
    assert actions.dtype == np.float32, actions.dtype
    assert bool(np.isfinite(actions).all())
    payload = {
        'schema': 'wam1-exact-slim-synthetic-cuda-action-probe/1',
        'time': datetime.datetime.now().astimezone().isoformat(),
        'status': 'PASS',
        'source_checkpoint': str(SOURCE),
        'checkpoint_sha256': EXPECTED_WEIGHT_SHA,
        'diagnostic_config': str(BUNDLE / 'config.yaml'),
        'diagnostic_statistics': str(BUNDLE / 'dataset_statistics.json'),
        'diagnostic_mapper_sha256': EXPECTED_DIAGNOSTIC_MAPPER_SHA,
        'main_mapper_sha256': EXPECTED_MAIN_MAPPER_SHA,
        'device': 'cuda:0',
        'model_cast': 'bfloat16',
        'flow_inference_steps': 10,
        'normalized_actions_shape': list(actions.shape),
        'normalized_actions_dtype': str(actions.dtype),
        'all_finite': True,
        'min': float(actions.min()),
        'max': float(actions.max()),
        'model_load_seconds': load_seconds,
        'query_seconds': query_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
        'boundary': 'Exact historical WAM1 slim weight with reconstructed diagnostic config/statistics, synthetic observation and isolated BF16 mapper override. No original WAM1 config, real observation, simulator or closed-loop success-rate claim.',
    }
    RECEIPT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
