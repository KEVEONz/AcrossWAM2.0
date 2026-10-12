import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_new_cohort_is_seeded_matched_and_honors_physical_action_time():
    manifest = json.loads((ROOT / 'manifests/robotwin_bottleneck_study_20261012_s0.json').read_text())
    recorded = manifest.pop('manifest_sha256')
    assert recorded == hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    assert manifest['gpu_ids'] == [1, 2, 3, 5]
    configs = {}
    for arm, item in manifest['configs'].items():
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        cfg = yaml.safe_load(path.read_text())
        configs[arm] = cfg
        policy = cfg['framework']['acrosswam2']
        assert cfg['seed'] == 0
        assert cfg['datasets']['vla_data']['sec_chunk'] * 30 == policy['action']['horizon']
        assert cfg['datasets']['vla_data']['per_device_batch_size'] * 4 * cfg['trainer']['gradient_accumulation_steps'] == 96
        assert cfg['trainer']['max_train_steps'] == 75000
        assert cfg['trainer']['num_warmup_steps'] == 1500
        assert cfg['datasets']['vla_data']['enable_primary_video_aug'] is False
        assert cfg['datasets']['vla_data']['train_split_all'] is False
    for horizon in (12, 36):
        l1 = copy.deepcopy(configs[f'l1_h{horizon}_none'])
        flow = copy.deepcopy(configs[f'flow_h{horizon}_none'])
        assert l1['datasets'] == flow['datasets'] and l1['trainer'] == flow['trainer']
        l1p, flowp = l1['framework']['acrosswam2'], flow['framework']['acrosswam2']
        for p in (l1p, flowp):
            p.pop('experiment_id')
            p['action'].pop('kind')
        assert l1p == flowp
    assert configs['flow_h36_none']['datasets'] == configs['flow_h36_direct']['datasets']
    assert configs['flow_h36_none']['framework']['acrosswam2']['action'] == configs['flow_h36_direct']['framework']['acrosswam2']['action']
