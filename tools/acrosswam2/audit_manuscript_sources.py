#!/usr/bin/env python3
"""Statically audit LaTeX manuscript references, inputs, labels, and delimiters."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _without_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        out = []
        escaped = False
        for char in line:
            if char == "%" and not escaped:
                break
            out.append(char)
            if char == "\\":
                escaped = not escaped
            else:
                escaped = False
        lines.append("".join(out))
    return "\n".join(lines)


def check_tex_structure(text: str) -> list[str]:
    source = _without_comments(text)
    errors: list[str] = []
    brace_stack: list[int] = []
    escaped = False
    for index, char in enumerate(source):
        if char == "\\":
            escaped = not escaped
            continue
        if char == "{" and not escaped:
            brace_stack.append(index)
        elif char == "}" and not escaped:
            if not brace_stack:
                errors.append(f"unmatched closing brace at character {index}")
            else:
                brace_stack.pop()
        escaped = False
    if brace_stack:
        errors.append(f"{len(brace_stack)} unmatched opening brace(s)")

    env_stack: list[tuple[str, int]] = []
    for match in re.finditer(r"\\(begin|end)\s*\{([^{}]+)\}", source):
        kind, name = match.group(1), match.group(2).strip()
        if kind == "begin":
            env_stack.append((name, match.start()))
        elif not env_stack:
            errors.append(f"end{{{name}}} without a matching begin")
        else:
            open_name, _ = env_stack.pop()
            if open_name != name:
                errors.append(f"environment mismatch: begin{{{open_name}}} / end{{{name}}}")
    if env_stack:
        errors.extend(f"begin{{{name}}} without a matching end" for name, _ in env_stack)
    return errors


def audit_paper(paper: Path, bib: Path | None = None) -> dict[str, Any]:
    paper = paper.resolve()
    source = paper.read_text(encoding="utf-8")
    clean = _without_comments(source)
    errors = check_tex_structure(source)
    inputs: list[str] = []
    graphics: list[str] = []

    for raw in re.findall(r"\\(?:input|include)\s*\{([^{}]+)\}", clean):
        candidate = (paper.parent / raw.strip()).resolve()
        inputs.append(str(candidate))
        if not candidate.is_file():
            errors.append(f"missing LaTeX input: {candidate}")

    for raw in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^{}]+)\}", clean):
        candidate = (paper.parent / raw.strip()).resolve()
        graphics.append(str(candidate))
        if not candidate.is_file():
            errors.append(f"missing figure file: {candidate}")

    bibliography_names: list[str] = []
    for group in re.findall(r"\\bibliography\s*\{([^{}]+)\}", clean):
        for name in group.split(","):
            bib_path = (paper.parent / f"{name.strip()}.bib").resolve()
            bibliography_names.append(str(bib_path))
            if not bib_path.is_file():
                errors.append(f"missing bibliography file: {bib_path}")
            elif bib is None:
                bib = bib_path

    if bib is None:
        errors.append("no bibliography file could be resolved")
        bib_keys: set[str] = set()
    else:
        bib_source = _without_comments(bib.read_text(encoding="utf-8"))
        bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_source))

    citation_keys: set[str] = set()
    citation_pattern = r"\\(?:citep|citet|cite|citealp|citealt)\*?\s*(?:\[[^\]]*\]\s*)*\{([^{}]+)\}"
    for group in re.findall(citation_pattern, clean):
        citation_keys.update(key.strip() for key in group.split(",") if key.strip())
    missing_citations = sorted(citation_keys - bib_keys)
    if missing_citations:
        errors.append(f"undefined citation key(s): {', '.join(missing_citations)}")

    all_texts = [clean]
    for path in inputs:
        candidate = Path(path)
        if candidate.is_file():
            all_texts.append(_without_comments(candidate.read_text(encoding="utf-8")))
    labels: set[str] = set()
    references: set[str] = set()
    for included_text in all_texts:
        labels.update(
            value for value in re.findall(r"\\label\s*\{([^{}]+)\}", included_text) if "#" not in value
        )
        references.update(
            value for value in re.findall(r"\\(?:ref|eqref|autoref)\s*\{([^{}]+)\}", included_text)
            if "#" not in value
        )
    missing_labels = sorted(references - labels)
    if missing_labels:
        errors.append(f"unresolved label(s): {', '.join(missing_labels)}")

    return {
        "paper": str(paper),
        "bibliographies": bibliography_names,
        "inputs": inputs,
        "figures": graphics,
        "citation_count": len(citation_keys),
        "label_count": len(labels),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", nargs="?", type=Path, default=Path("iclr2027/acrosswam2_v1.tex"))
    parser.add_argument("--bib", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = audit_paper(args.paper, args.bib)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
