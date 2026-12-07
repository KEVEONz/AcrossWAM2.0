#!/usr/bin/env python3
"""Create a CVPR 2027 review-layout copy of the frozen AcrossWAM2 draft.

This changes page geometry, bibliography style and float widths only.  The
scientific prose and numerical tables remain tied to the ICLR-style source.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'iclr2027/acrosswam2_v1.tex'
MAIN_TABLES = ROOT / 'docs/reports/frozen_indices/libero10_multiseed_main_tables.tex'
TASK_TABLE = ROOT / 'docs/reports/frozen_indices/libero10_per_task_multiseed.tex'
EXPECTED_SOURCE_SHA256 = 'b5e70f230abbcfc08331547252593b2354f1ddb6806e6e1375ec9bfa92373f6f'
EXPECTED_MAIN_TABLES_SHA256 = 'f91aad9734fc0760943907f8bfba6f2b78cd6d47d73f41bd79fe5d302a24aeaf'
EXPECTED_TASK_TABLE_SHA256 = '4d94895aea28338b9f21e88d5083b370beb3749143ec209a8e7f35c28cd15f94'

PREAMBLE = r'''% AcrossWAM2 manuscript in the official CVPR 2027 author-kit review layout.
% The source claims and values are inherited from the pinned ICLR-style draft.
\documentclass[10pt,twocolumn,letterpaper]{article}
\PassOptionsToPackage{table}{xcolor}
\usepackage[review]{cvpr}
\input{math_commands.tex}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{microtype}
\usepackage{booktabs,graphicx,multirow,tabularx,makecell,xspace,url}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}
\def\confName{CVPR}
\def\confYear{2027}
\newcommand{\wam}{{\upshape\textsc{AcrossWAM2}}\xspace}
\newcommand{\ctx}{\mathcal{C}}
\newcommand{\feat}{\mathcal{F}}
\newcommand{\todo}[1]{\textcolor{red}{\textbf{[TO VERIFY: #1]}}}
\title{AcrossWAM2: A Compact Adapter-Based Predictive Interface for Robot Policies}
\author{Anonymous Authors}
\begin{document}
\maketitle
'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of {old[:80]!r}')
    return text.replace(old, new)


def make() -> None:
    for path, expected in ((SOURCE, EXPECTED_SOURCE_SHA256),
                           (MAIN_TABLES, EXPECTED_MAIN_TABLES_SHA256),
                           (TASK_TABLE, EXPECTED_TASK_TABLE_SHA256)):
        if sha(path) != expected:
            raise ValueError(f'Frozen source changed; re-audit before syncing CVPR: {path}')
    src = SOURCE.read_text()
    body = src.split('\\begin{abstract}', 1)[1]
    main_body, supplement = body.split('\\appendix\n', 1)
    main_body = '\\begin{abstract}' + main_body
    main_body = main_body.split('\\bibliography{iclr2027_conference}', 1)[0]
    main_body = one(main_body,
        r'Per-task descriptive counts are included in Appendix~\ref{app:per_task}.',
        r'Per-task descriptive counts are included in the supplementary material.')
    main_body = one(main_body,
        r'\input{../docs/reports/frozen_indices/libero10_multiseed_main_tables.tex}',
        r'\input{tables/libero10_multiseed_main_tables_cvpr.tex}')
    main_body = one(main_body,
        r'../docs/manuscripts/figures/acrosswam2_architecture_v1.png',
        r'figures/acrosswam2_pipeline_cvpr.pdf')
    main_body = one(main_body,
        r'\caption{\textbf{Implemented AcrossWAM2 dataflow.} A VLM-family adapter maps current images and instruction to a fixed-width policy context. The optional world student predicts future OpenCLIP spatial features, which are fused through a learned gate before action-chunk decoding. Dashed arrows denote training-only feature supervision. The mature LIBERO comparisons depicted here do not call VAM2.}',
        r'\caption{\textbf{AcrossWAM2 training and deployed policy pipeline.} The upper lane shows frozen OpenCLIP supervision at 0.2 and 0.4 s: current/future spatial targets supervise the student and anchor, while the policy also receives an action loss. The lower lane shows the Qwen3.5-backed LIBERO policy: image/instruction tokens enter the family adapter and fixed \(64\times512\) context; direct or residual future-feature predictions condition gated cross-attention before the 50-step action expert. E1/E2W use an exact gate-zero bypass. Dashed links carry training losses; the target encoder and future observations are absent at inference. VAM2 is a separate experimental branch, not a component of these mature LIBERO comparisons.}')
    main_body = one(main_body,
        r'../docs/manuscripts/figures/libero10_paired_comparison_v2.pdf',
        r'figures/libero10_paired_comparison_v2.pdf')
    main_body = one(main_body,
        r'\label{fig:multiseed}' + '\n' + r'\end{figure*}',
        r'''\label{fig:multiseed}
\end{figure*}

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/libero_qwen_e1_success_rollouts.pdf}
\end{figure*}''')
    main_body = one(main_body,
        r'Per-task descriptive counts are included in the supplementary material. They show substantial task heterogeneity; the aggregate ranking should not be interpreted as uniform improvement across all tasks.',
        r'Per-task descriptive counts and a visualization of all paired E1--E2D episode outcomes are included in the supplementary material. They show substantial task heterogeneity; the aggregate ranking should not be interpreted as uniform improvement across all tasks. For visual context, the success-frame montage in this Results section shows a new rerun of three selected LIBERO-10 episodes using a locally available Qwen E1 checkpoint after 5,000 steps. These are not the validation-selected 25,000-step policies in the matched three-seed results, and the selected 3/3 successes are not a benchmark success estimate.')
    # The source SHA is longer than one CVPR column; keep all digits but admit
    # line breaks between 8-character groups.
    main_body = re.sub(r'\\texttt\{([0-9a-f]{64})\}',
                       lambda m: r'\texttt{' + r'\allowbreak '.join(
                           m.group(1)[i:i + 8] for i in range(0, 64, 8)) + '}',
                       main_body)
    for label in ('persistence', 'language', 'params'):
        caption_end = f'\\label{{tab:{label}}}'
        before, tail = main_body.split(caption_end, 1)
        if not before.endswith('\n'):
            raise ValueError(f'Unexpected table label context: {label}')
        at = before.rfind('\\begin{table}[t]')
        if at < 0:
            raise ValueError(f'Expected table before {label}')
        before = before[:at] + before[at:].replace('\\begin{table}[t]', '\\begin{table*}[t]', 1)
        if '\\end{table}' not in tail:
            raise ValueError(f'Expected table end after {label}')
        tail = tail.replace('\\end{table}', '\\end{table*}', 1)
        main_body = before + caption_end + tail
    main = (PREAMBLE + main_body.rstrip() + '\n'
            + r'''{\small
\bibliographystyle{ieeenat_fullname}
\bibliography{iclr2027_conference}
}
\end{document}
''')
    supplement = supplement.rsplit('\\end{document}', 1)[0]
    supplement = one(supplement,
        r'\input{../docs/reports/frozen_indices/libero10_per_task_multiseed.tex}',
        r'\input{tables/libero10_per_task_multiseed_cvpr.tex}')
    supplement = one(supplement,
        r'\texttt{docs/reports/frozen\_indices/libero10\_per\_task\_multiseed.csv}',
        r'\path{docs/reports/frozen_indices/libero10_per_task_multiseed.csv}')
    supplement = one(supplement,
        r'\input{tables/libero10_per_task_multiseed_cvpr.tex}',
        r'''\input{tables/libero10_per_task_multiseed_cvpr.tex}

\section{Exact-Paired Episode Outcome Map}
The visualization below contains every one of the 300 exact-paired E1--E2D task--episode keys across the three training seeds used in the main paper. The map provides task/seed-level context for the descriptive aggregate difference; episode cells are not independent training replicates.

\begin{figure}[htbp]
    \centering
    \includegraphics[width=\linewidth]{figures/libero10_paired_outcomes_cvpr.pdf}
    \caption{\textbf{Visualization of exact-paired LIBERO-10 outcomes.} Each cell is one task--episode key for no-world E1 and Direct E2D in the same training seed (10 tasks by 10 fixed episodes per seed). Green denotes both policies succeed, blue E2D only, orange E1 only, and gray both fail. All 300 paired keys are shown: 225 both succeed, 38 E2D only, 26 E1 only, and 11 both fail. Source JSONLs match the frozen evaluation hashes.}
    \label{fig:paired_outcomes_supp}
\end{figure}''')
    supplement_text = (PREAMBLE.replace(
        'AcrossWAM2: A Compact Adapter-Based Predictive Interface for Robot Policies',
        'AcrossWAM2: Supplementary Material').replace(
        r'\documentclass[10pt,twocolumn,letterpaper]{article}',
        r'\documentclass[10pt,letterpaper]{article}')
        + '\\appendix\n' + supplement.strip() + '\n\\end{document}\n')
    tables = MAIN_TABLES.read_text().replace('\\begin{table}[t]',
                                            '\\begin{table*}[t]').replace(
                                            '\\end{table}', '\\end{table*}')
    if tables.count('\\begin{table*}[t]') != 2 or tables.count('\\end{table*}') != 2:
        raise ValueError('Unexpected main table count')
    task_table = TASK_TABLE.read_text().replace('\\begin{table}[t]',
                                                '\\begin{table}[h]')
    if task_table.count('\\begin{table}[h]') != 1:
        raise ValueError('Unexpected task table count')
    (HERE / 'tables').mkdir(exist_ok=True)
    (HERE / 'acrosswam2_cvpr2027.tex').write_text(main)
    (HERE / 'acrosswam2_cvpr2027_supplement.tex').write_text(supplement_text)
    (HERE / 'tables/libero10_multiseed_main_tables_cvpr.tex').write_text(tables)
    (HERE / 'tables/libero10_per_task_multiseed_cvpr.tex').write_text(task_table)
    (HERE / 'figures').mkdir(exist_ok=True)
    for source, destination in (
        (ROOT / 'iclr2027/math_commands.tex', HERE / 'math_commands.tex'),
        (ROOT / 'iclr2027/iclr2027_conference.bib', HERE / 'iclr2027_conference.bib'),
        (ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.pdf',
         HERE / 'figures/libero10_paired_comparison_v2.pdf'),
    ):
        shutil.copyfile(source, destination)
    print(f'Prepared main and supplement from {sha(SOURCE)}')


if __name__ == '__main__':
    make()
