#!/usr/bin/env python3
"""Build a self-contained A&A / arXiv LaTeX submission archive for Paper II.

Stages all LaTeX sources, A&A style files, precompiled main.bbl, references.bib,
and every referenced figure into a clean self-contained directory (rewriting
`../figures/` -> `figures/` only in the staged copy), optionally compresses
large photographic PNG cutouts to high-quality JPEG, verifies a clean standalone
`pdflatex` compile from scratch (just like arXiv), and writes a clean tarball:

    paper/astrolink_paper2_submission.tar.gz

Usage:
    .venv/bin/python src/33_build_submission_tarball.py
    .venv/bin/python src/33_build_submission_tarball.py --no-compress-png
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = ROOT / "figures"
OUT_TARBALL = PAPER_DIR / "astrolink_paper2_submission.tar.gz"

REQUIRED_ROOT_FILES = [
    "main.tex",
    "main.bbl",
    "references.bib",
    "aa.cls",
    "aa.bst",
    "lineno.sty",
    "linenoaa.sty",
]

FIG_RE = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^}]+)(\})")
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")


def collect_referenced_tex(root_tex: Path) -> list[Path]:
    """Recursively collect all \\input-referenced .tex files under PAPER_DIR (ignoring commented lines)."""
    found: list[Path] = []
    seen: set[Path] = set()
    queue = [root_tex]
    while queue:
        cur = queue.pop(0)
        if cur in seen or not cur.exists():
            continue
        seen.add(cur)
        found.append(cur)
        for line in cur.read_text().splitlines():
            code = line.split("%", 1)[0]
            for rel in INPUT_RE.findall(code):
                rel_p = Path(rel)
                if rel_p.suffix != ".tex":
                    rel_p = rel_p.with_suffix(".tex")
                target = (PAPER_DIR / rel_p).resolve()
                if target not in seen:
                    queue.append(target)
    return found


def collect_referenced_figures(tex_files: list[Path]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for tf in tex_files:
        txt = tf.read_text()
        for _, path_str, _ in FIG_RE.findall(txt):
            name = Path(path_str).name
            if name not in seen:
                seen.add(name)
                found.append(name)
    return found


def stage_submission(stage_dir: Path, compress_png_mb: float | None) -> tuple[list[Path], dict[str, str]]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_ROOT_FILES:
        src = PAPER_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"Required submission file missing: {src}")
        shutil.copy2(src, stage_dir / fname)

    ref_tex_src = collect_referenced_tex(PAPER_DIR / "main.tex")
    staged_tex: list[Path] = []
    for src_tf in ref_tex_src:
        rel = src_tf.relative_to(PAPER_DIR.resolve())
        dst_tf = stage_dir / rel
        dst_tf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_tf, dst_tf)
        staged_tex.append(dst_tf)

    ref_figs = collect_referenced_figures(staged_tex)
    dst_fig = stage_dir / "figures"
    dst_fig.mkdir(parents=True, exist_ok=True)

    renamed: dict[str, str] = {}
    for fname in ref_figs:
        src = FIG_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"Referenced figure not found: {src}")
        size_mb = src.stat().st_size / (1024 * 1024)
        if compress_png_mb is not None and src.suffix.lower() == ".png" and size_mb >= compress_png_mb:
            jpg_name = src.with_suffix(".jpg").name
            img = Image.open(src).convert("RGB")
            img.save(dst_fig / jpg_name, format="JPEG", quality=92, optimize=True)
            renamed[fname] = jpg_name
            new_mb = (dst_fig / jpg_name).stat().st_size / (1024 * 1024)
            print(f"  [compress] {fname} ({size_mb:.2f} MB) -> {jpg_name} ({new_mb:.2f} MB)")
        else:
            shutil.copy2(src, dst_fig / fname)

    # Rewrite ../figures/<name> -> figures/<new_name> in staged .tex files only
    for tf in staged_tex:
        txt = tf.read_text()

        def _repl(m: re.Match[str]) -> str:
            orig_name = Path(m.group(2)).name
            new_name = renamed.get(orig_name, orig_name)
            return f"{m.group(1)}figures/{new_name}{m.group(3)}"

        new_txt = FIG_RE.sub(_repl, txt)
        if new_txt != txt:
            tf.write_text(new_txt)

    return staged_tex, renamed


def verify_standalone_compile(stage_dir: Path) -> tuple[int, float]:
    """Copy staged files to an isolated temp dir and run 2x pdflatex (arXiv-style, using main.bbl)."""
    with tempfile.TemporaryDirectory(prefix="astrolink_sub_verify_") as tmp:
        build_dir = Path(tmp) / "build"
        shutil.copytree(stage_dir, build_dir)
        for pass_idx in (1, 2):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                cwd=build_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                tail = "\n".join(proc.stdout.splitlines()[-40:])
                raise RuntimeError(f"Standalone pdflatex pass {pass_idx} failed:\n{tail}")

        log = (build_dir / "main.log").read_text(errors="replace")
        bad = [
            ln for ln in log.splitlines()
            if any(k in ln for k in ("Undefined control sequence", "undefined on input line", "There were undefined", "Overfull", "Error", "Around "))
        ]
        if bad:
            print("  [warn] Standalone compile notices:")
            for ln in bad[:20]:
                print("    ", ln)

        m = re.search(r"Output written on main\.pdf \((\d+) pages, (\d+) bytes\)", log)
        if not m:
            raise RuntimeError("Could not confirm PDF output in standalone main.log")
        pages = int(m.group(1))
        pdf_mb = int(m.group(2)) / (1024 * 1024)
        return pages, pdf_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Build A&A / arXiv submission tarball.")
    parser.add_argument(
        "--compress-png-mb",
        type=float,
        default=3.0,
        help="Convert referenced PNGs >= this size (MB) to quality-92 JPEG in the submission archive (default: 3.0).",
    )
    parser.add_argument(
        "--no-compress-png",
        action="store_true",
        help="Keep all PNG figures verbatim without JPEG conversion.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_TARBALL,
        help=f"Output tarball path (default: {OUT_TARBALL}).",
    )
    args = parser.parse_args()
    threshold = None if args.no_compress_png else args.compress_png_mb

    with tempfile.TemporaryDirectory(prefix="astrolink_sub_stage_") as tmp:
        stage_dir = Path(tmp) / "stage"
        print("Staging self-contained A&A / arXiv submission...")
        staged_tex, _ = stage_submission(stage_dir, threshold)

        print("Verifying clean standalone pdflatex compile (arXiv mode, 2 passes)...")
        pages, pdf_mb = verify_standalone_compile(stage_dir)
        print(f"  [OK] Standalone PDF compiled cleanly: {pages} pages ({pdf_mb:.2f} MB)")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.out, "w:gz") as tar:
            for item in sorted(stage_dir.rglob("*")):
                if item.is_file():
                    tar.add(item, arcname=item.relative_to(stage_dir))

        tar_mb = args.out.stat().st_size / (1024 * 1024)
        n_files = sum(1 for p in stage_dir.rglob("*") if p.is_file())
        print(f"\nWrote submission archive: {args.out} ({tar_mb:.2f} MB, {n_files} files)")
        if tar_mb >= 50.0:
            print("  [WARNING] Archive exceeds arXiv 50 MB source limit!")
        else:
            print(f"  [OK] Comfortably under arXiv 50 MB source limit ({50.0 - tar_mb:.1f} MB headroom).")


if __name__ == "__main__":
    main()
