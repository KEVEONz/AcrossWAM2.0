#!/usr/bin/env python3
"""Make a self-contained CVPR source ZIP and a byte-checked build manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import pymupdf

HERE = Path(__file__).resolve().parent
OUT = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_cvpr2027_20261029')
FILES = [
    'README.md', 'build_cvpr2027.sh', 'cvpr.sty', 'ieeenat_fullname.bst',
    'ieeenat_etal.bst',
    'math_commands.tex', 'iclr2027_conference.bib',
    'acrosswam2_cvpr2027.tex', 'acrosswam2_cvpr2027_supplement.tex',
    'tables/libero10_multiseed_main_tables_cvpr.tex',
    'tables/libero10_per_task_multiseed_cvpr.tex',
    'figures/acrosswam2_pipeline_cvpr.pdf',
    'figures/libero10_paired_comparison_v2.pdf',
    'figures/libero10_paired_outcomes_cvpr.pdf',
    'figures/libero10_paired_outcomes_receipt.json',
    'figures/libero_qwen_e1_success_rollouts.pdf',
    'figures/libero_qwen_e1_success_rollouts_receipt.json',
    'figures/figure_qa.md', 'render_cvpr_figures.py',
    'render_success_rollouts_20261030.py',
    'tables/robotwin_control_factorial_cvpr.tex',
    'tables/vam2_libero_long_budget_cvpr.tex',
    'tables/robotwin_full_controls_cvpr.tex',
    'audit_completed_results_20261030.py', 'package_cvpr2027.py',
]
FILES += sorted(str(p.relative_to(HERE)) for p in (HERE / 'results_20261030').rglob('*')
                if p.is_file())
FILES += ['citation_expansion_20261030/' + name for name in (
    'existing_verified.json', 'vla_candidates.json', 'world_candidates.json',
    'root_additions.json', 'used_references.json', 'citation_audit.json',
    'citation_map.tsv', 'verify_citations.py',
)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_path = HERE / 'results_20261030/receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'PASS':
        raise ValueError('Completed-results audit must pass before packaging')
    citation_audit_path = HERE / 'citation_expansion_20261030/citation_audit.json'
    citation_audit = json.loads(citation_audit_path.read_text())
    if (citation_audit['status'] != 'PASS_40_SOURCE_MAPPED_AND_RESOLVED_REFERENCES'
            or citation_audit['currently_cited'] != 40
            or citation_audit['bibliography_sha256'] != sha(HERE / 'iclr2027_conference.bib')
            or citation_audit['source_tex_sha256'] != sha(HERE / 'acrosswam2_cvpr2027.tex')
            or citation_audit.get('bibliography_style_sha256') != sha(HERE / 'ieeenat_etal.bst')):
        raise ValueError('Citation audit is missing, stale or incomplete')
    for source in receipt['source_files'].values():
        if sha(HERE / source['archive']) != source['sha256']:
            raise ValueError('Evidence snapshot hash mismatch')
    for name, expected in {
        'tables/libero10_multiseed_main_tables_cvpr.tex': '04bb9756a9398a6c5d2706ec80f8dbb14b96d4b95b9e2f1dc0ba9a5b3dfca3b9',
        'tables/libero10_per_task_multiseed_cvpr.tex': '9d9e10c6d45af5a44c09d4fa5ce7b152ff141f08fe3f0bcc209b50d2c211acd9',
    }.items():
        if sha(HERE / name) != expected:
            raise ValueError('Primary three-seed LIBERO table changed')
    zip_path = OUT / 'acrosswam2_cvpr2027_source.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as packed:
        for name in FILES:
            path = HERE / name
            if not path.is_file():
                raise FileNotFoundError(path)
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            packed.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED,
                            compresslevel=9)
    main_pdf = OUT / 'acrosswam2_cvpr2027.pdf'
    supp_pdf = OUT / 'acrosswam2_cvpr2027_supplement.pdf'
    video_run = HERE / 'success_visuals_20261030/eval_runs/qwen_e1_5000_new_success_video/t3e1_seed0_chunk8_gpu6_20261030/suites/libero_10'
    inventory = json.loads((video_run / 'video_inventory.json').read_text())
    if len(inventory) != 3 or any(not row['success'] for row in inventory):
        raise ValueError('Expected exactly three confirmed success videos')
    video_bundle = OUT / 'acrosswam2_new_qwen_e1_success_videos_20261030.zip'
    with zipfile.ZipFile(video_bundle, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as packed:
        for path in [video_run / 'summary.json', video_run / 'episodes.jsonl',
                     video_run / 'video_inventory.json',
                     HERE / 'success_visuals_20261030/protocol.txt',
                     HERE / 'figures/libero_qwen_e1_success_rollouts_receipt.json',
                     *[Path(row['video']) for row in inventory]]:
            info = zipfile.ZipInfo(path.name, date_time=(2026, 10, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            packed.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED,
                            compresslevel=6)
    with tempfile.TemporaryDirectory(prefix='acrosswam2_cvpr_clean_') as tmp:
        tmp = Path(tmp)
        source = tmp / 'source'
        source.mkdir()
        with zipfile.ZipFile(zip_path) as packed:
            packed.extractall(source)
        build = tmp / 'build'
        subprocess.run(['bash', str(source / 'build_cvpr2027.sh'), str(build)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        clean_match = True
        for name in ('acrosswam2_cvpr2027', 'acrosswam2_cvpr2027_supplement'):
            with pymupdf.open(OUT / f'{name}.pdf') as delivered, \
                    pymupdf.open(build / f'{name}.pdf') as clean:
                if len(delivered) != len(clean):
                    clean_match = False
                    break
                for left, right in zip(delivered, clean):
                    if (left.get_text() != right.get_text() or
                        left.get_pixmap(matrix=pymupdf.Matrix(1, 1)).samples !=
                            right.get_pixmap(matrix=pymupdf.Matrix(1, 1)).samples):
                        clean_match = False
                        break
        if not clean_match:
            raise ValueError('Clean standalone build differs in text or 72-dpi render')
    with pymupdf.open(main_pdf) as pdf:
        pages = len(pdf)
        reference_page = next((i for i, page in enumerate(pdf, 1)
                               if 'References' in page.get_text()), None)
        if reference_page is None or reference_page > 8:
            raise ValueError(f'Unexpected page geometry: {pages}, refs {reference_page}')
        text = ' '.join(' '.join(page.get_text().split()) for page in pdf)
        for required in ('AcrossWAM2 training and deployed policy pipeline',
                         'New successful Qwen E1 5k rollouts'):
            if required not in text:
                raise ValueError(f'Missing figure/caption evidence: {required}')
        for extended in ('Completed paired RoboTwin control comparison',
                         'Completed VAM2-backbone LIBERO-10 evaluations',
                         '39.76%', '40.00%'):
            if extended in text:
                raise ValueError(f'Extended result returned to main text: {extended}')
    if 'selected 3/3 successes are not a benchmark success estimate' not in (
            HERE / 'acrosswam2_cvpr2027.tex').read_text():
        raise ValueError('Main Results lost the qualitative-scope caveat')
    with pymupdf.open(supp_pdf) as pdf:
        text = ' '.join(' '.join(page.get_text().split()) for page in pdf)
        for required in ('Visualization of exact-paired LIBERO-10 outcomes',
                         'Completed paired RoboTwin control comparison',
                         'Completed VAM2-backbone LIBERO-10 evaluations',
                         '13/40', '26/40'):
            if required not in text:
                raise ValueError(f'Supplement lost retained evidence: {required}')
    flags = {}
    for name in ('acrosswam2_cvpr2027', 'acrosswam2_cvpr2027_supplement'):
        log = (OUT / f'{name}.log').read_text(errors='replace')
        flags[name] = {term: term in log for term in
                       ('Overfull \\hbox', 'Overfull \\vbox', 'Float too large',
                        'There were undefined citations',
                        'There were undefined references', 'Fatal error')}
        if any(flags[name].values()):
            raise ValueError(f'Blocking LaTeX log flags: {name}')
    manifest = {
        'schema': 'acrosswam2-cvpr2027-citations/5',
        'status': 'PASS_REFERENCES_MAIN_SCOPE_AND_STANDALONE_BUILD',
        'mode': 'anonymous review',
        'template_archive': str(HERE.parent / 'docs/author-kit-CVPR2027-v1-latex.zip'),
        'template_archive_sha256': sha(HERE.parent / 'docs/author-kit-CVPR2027-v1-latex.zip'),
        'source_draft_sha256': sha(HERE.parent / 'iclr2027/acrosswam2_v1.tex'),
        'source_dir': str(HERE),
        'source_files_sha256': {name: sha(HERE / name) for name in FILES},
        'source_zip': str(zip_path), 'source_zip_sha256': sha(zip_path),
        'main_pdf': str(main_pdf), 'main_pdf_sha256': sha(main_pdf),
        'main_pages_including_references': pages,
        'references_begin_page': reference_page,
        'supplement_pdf': str(supp_pdf), 'supplement_pdf_sha256': sha(supp_pdf),
        'supplement_pages': len(pymupdf.open(supp_pdf)),
        'new_success_video_bundle': str(video_bundle),
        'new_success_video_bundle_sha256': sha(video_bundle),
        'completed_results_receipt': str(receipt_path),
        'completed_results_receipt_sha256': sha(receipt_path),
        'citation_audit': str(citation_audit_path),
        'citation_audit_sha256': sha(citation_audit_path),
        'log_blocking_flags': flags,
        'qa': {
            'self_contained_zip_clean_build': 'PASS_TEXT_AND_72DPI_RENDER_EQUAL',
            'figure_source_preflight': 'PASS_21_CHECKS',
            'figure_pdf_min_glyph_pt': {'pipeline': 5.8, 'paired_outcomes': 6.3},
            'figure_alignment_and_collision': 'PASS',
            'paired_episode_source': 'historical_SHA256_verified_archive',
            'paired_episodes_shown': 300,
            'joint_counts': {'both_success': 225, 'e2d_only': 38,
                             'e1_only': 26, 'both_fail': 11},
            'experimental_data_changed': False,
            'paper_result_placement_changed': True,
            'primary_three_seed_LIBERO_tables_changed': False,
            'extended_RoboTwin_and_VAM2_results_placement': 'supplement only',
            'previous_cited_references': 13,
            'cited_references': 40,
            'reference_author_display': 'First five names followed by et al. for lists longer than five; complete names retained in BibTeX',
            'all_cited_references_source_mapped': True,
            'uncited_bibliography_padding': False,
            'completed_VAM2_LIBERO_evaluations': 8,
            'completed_VAM2_LIBERO_episode_records': 800,
            'completed_RoboTwin_full_control_episode_records': 7500,
            'completed_RoboTwin_full_controls': {
                arm: {k: row[k] for k in ('successes', 'episodes')}
                for arm, row in receipt['robotwin_full_raster']['arms'].items()},
            'completed_RoboTwin_factorial_episode_records': 120,
            'separate_replanning_diagnostic': receipt['replanning'],
            'completed_result_sources_hash_checked': len(receipt['source_files']),
            'new_qualitative_rollouts': '3/3 selected task-0/1/2 episode-0 Qwen E1 5k reruns; not a mature benchmark result',
        },
        'note': 'The focused main text now cites 40 source-checked references (previously 13), with mechanism-based related work and method/evaluation attribution. Full ordered metadata, support boundaries and citation locations are packaged. Primary LIBERO data and figures are unchanged. Extended RoboTwin control and VAM2 transfer results remain supplementary.',
    }
    (OUT / 'build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': manifest['status'], 'main_pages': pages,
                      'references_begin_page': reference_page,
                      'main_pdf_sha256': manifest['main_pdf_sha256'],
                      'source_zip_sha256': manifest['source_zip_sha256']}))


if __name__ == '__main__':
    main()
