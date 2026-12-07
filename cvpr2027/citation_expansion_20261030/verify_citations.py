#!/usr/bin/env python3
"""Check the selected primary-source records against source and built citations.

Source verification is recorded in used_references.json; this local check does
not claim to re-query publishers. A local bibliography style abbreviates long
author lists while the BibTeX database retains complete author metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def entries(text: str) -> dict[str, str]:
    result = {}
    for match in re.finditer(r'(?m)^@(\w+)\s*\{\s*([^,]+),', text):
        key = match.group(2).strip()
        require(key not in result, f'Duplicate bibliography key: {key}')
        i, depth = match.end(), 1
        while i < len(text) and depth:
            depth += (text[i] == '{') - (text[i] == '}')
            i += 1
        require(depth == 0, f'Unbalanced BibTeX entry: {key}')
        result[key] = text[match.start():i]
    return result


def field(entry: str, name: str) -> str | None:
    match = re.search(r'\b' + re.escape(name) + r'\s*=\s*\{', entry)
    if match is None:
        return None
    i, depth, start = match.end(), 1, match.end()
    while i < len(entry) and depth:
        depth += (entry[i] == '{') - (entry[i] == '}')
        i += 1
    require(depth == 0, f'Unbalanced field: {name}')
    return entry[start:i-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, default=Path(
        '/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_cvpr2027_20261029'))
    args = parser.parse_args()
    tex = (SOURCE / 'acrosswam2_cvpr2027.tex').read_text()
    bib_path = SOURCE / 'iclr2027_conference.bib'
    bib = entries(bib_path.read_text())
    used = {key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', tex)
            for key in group.split(',')}
    records = {row['bibkey']: row for row in json.loads((HERE / 'used_references.json').read_text())}
    require(len(used) == 40 and used == set(bib) == set(records),
            'Cited keys, selected metadata and bibliography must match exactly (40)')
    require(r'\nocite' not in tex, 'Do not inflate the bibliography with uncited entries')
    identifiers = {}
    source_authors = {}
    for key in sorted(used):
        row, entry = records[key], bib[key]
        status = row.get('verified_status', row.get('verification_status', ''))
        require(status.startswith('verified'), f'Unverified candidate: {key}')
        require(bool(row.get('primary_urls_inspected')), f'Missing primary source: {key}')
        require(bool(row.get('supported_clause')) and bool(row.get('boundary')),
                f'Missing support/boundary mapping: {key}')
        require(bool(row.get('citation_locations')), f'Missing manuscript location: {key}')
        require(int(field(entry, 'year')) == row['year'], f'Publication-year mismatch: {key}')
        author = field(entry, 'author')
        require(author is not None and 'others' not in author, f'Incomplete author export: {key}')
        count = len(re.split(r'\s+and\s+', author))
        source_authors[key] = count
        if key == 'openx2023':
            require(author == '{Open X-Embodiment Collaboration}'
                    and row.get('rendered_author') == 'Open X-Embodiment Collaboration',
                    'OXE group attribution must remain explicit and source-backed')
        else:
            require(count == len(row['authors']), f'Ordered author-count mismatch: {key}')
        for name in ('doi', 'eprint'):
            value = field(entry, name)
            if value:
                identifier = name + ':' + value.casefold()
                require(identifier not in identifiers, f'Duplicate publication identifier: {key}')
                identifiers[identifier] = key
        if entry.startswith('@misc') and field(entry, 'eprint'):
            require('arXiv preprint' in (field(entry, 'note') or ''),
                    f'Preprint status must be explicit: {key}')
    aux = (args.build / 'acrosswam2_cvpr2027.aux').read_text()
    cited = set(re.findall(r'\\bibcite\{([^}]+)\}', aux))
    bbl = (args.build / 'acrosswam2_cvpr2027.bbl').read_text()
    require(cited == used and bbl.count(r'\bibitem') == 40,
            'Built bibliography does not resolve all selected references')
    require(r'\bibliographystyle{ieeenat_etal}' in tex,
            'Main source must use the abbreviated-author bibliography style')
    body_by_key = dict(re.findall(r'\\bibitem\[.*?\]\{([^}]+)\}\s*\n(.*?)(?=\\bibitem|\\end\{thebibliography\})',
                                  bbl, re.S))
    require(set(body_by_key) == used, 'Cannot inspect every rendered reference')
    abbreviated = {key for key, count in source_authors.items() if count > 5}
    for key, body in body_by_key.items():
        author_text = body.split('\n\\newblock', 1)[0]
        require(('et~al.' in author_text) == (key in abbreviated),
                f'Unexpected author-list abbreviation: {key}')
    blg = (args.build / 'acrosswam2_cvpr2027.blg').read_text()
    require('Warning--' not in blg and 'error message' not in blg,
            'BibTeX reports a warning or error')
    require('tables/robotwin_full_controls_cvpr.tex' not in tex
            and 'tables/vam2_libero_long_budget_cvpr.tex' not in tex,
            'Extended result tables must stay in the supplement')
    report = json.loads((HERE / 'citation_audit.json').read_text())
    report.update({
        'status': 'PASS_40_SOURCE_MAPPED_AND_RESOLVED_REFERENCES',
        'built_bibliography_count': bbl.count(r'\bibitem'),
        'bibliography_sha256': hashlib.sha256(bib_path.read_bytes()).hexdigest(),
        'source_tex_sha256': hashlib.sha256(tex.encode()).hexdigest(),
        'source_author_counts': source_authors,
        'author_display_counts': {key: min(count, 5) for key, count in source_authors.items()},
        'abbreviated_author_lists': len(abbreviated),
        'author_display_rule': 'List all names up to five; otherwise first five followed by et al.',
        'bibliography_style_sha256': hashlib.sha256((SOURCE / 'ieeenat_etal.bst').read_bytes()).hexdigest(),
        'uncited_padding': False,
        'unresolved_citations': False,
        'bibtex_warnings': False,
    })
    (HERE / 'citation_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': report['status'], 'references': 40,
                      'previous_references': 13, 'newly_cited': 27}))


if __name__ == '__main__':
    main()
