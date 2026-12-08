#!/usr/bin/env python3
"""
build_report.py — Local self-contained HTML report builder.

Commands:
  init   Split an existing monolithic HTML report into a lightweight Git-friendly
         assets/report_template.html + image files + assets/manifest.json.
  build  (Optionally) regenerate Figure 2 from CSV, encode all assets to base64,
         and assemble the complete offline-ready HTML file.
         
# explicit venv interpreter
& ".venv\Scripts\python.exe" scripts\build_report.py build --template report\assets\report_template.html --assets-dir report\assets --csv data\summaries\hourly_states_31d.csv --dpi 300 --out report\commencement_bay_v5_report.html

# or activate first, then plain python
.\.venv\Scripts\Activate.ps1
python scripts\build_report.py build --template report\assets\report_template.html --assets-dir report\assets --csv data\summaries\hourly_states_31d.csv --dpi 300 --out report\commencement_bay_v5_report.html
"""

import argparse
import base64
import importlib
import json
import re
from pathlib import Path

# Figure 2 renderer now lives in scripts/02_plot_acoustic_figures.py
# (module name starts with a digit, so it loads via importlib).
render_fig2 = importlib.import_module("02_plot_acoustic_figures").render_fig2


ASSET_SPECS = [
    ("FIG1_DATA_URI",  "fig1_map"),
    ("FIG2_DATA_URI",  "fig2_heatmap"),
    ("FIG2B_DATA_URI", "fig2b_separation"),
    ("FIG3_DATA_URI",  "fig3_longitudinal"),
    ("FIG4_DATA_URI",  "fig4_overpressure"),
    ("FIG5_DATA_URI",  "fig5_plume_photo"),
]

DATA_URI_RE = re.compile(r'src="data:image/(png|jpeg|jpg|webp|svg\+xml);base64,([^"]+)"')


def cmd_init(args: argparse.Namespace) -> None:
    # Byte-preserving IO: text-mode read/write would rewrite LF as CRLF on Windows.
    html_text = args.source.read_bytes().decode("utf-8")
    matches = list(DATA_URI_RE.finditer(html_text))

    if len(matches) != len(ASSET_SPECS):
        raise SystemExit(
            f"Expected {len(ASSET_SPECS)} embedded data-URI images in {args.source}, found {len(matches)}."
        )

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    idx = 0

    def _replace(match: re.Match) -> str:
        nonlocal idx
        fmt, b64_payload = match.group(1), match.group(2)
        ext = "jpg" if fmt in ("jpeg", "jpg") else ("svg" if fmt == "svg+xml" else fmt)
        token, stem = ASSET_SPECS[idx]
        filename = f"{stem}.{ext}"
        (args.assets_dir / filename).write_bytes(base64.b64decode(b64_payload))
        manifest[token] = filename
        idx += 1
        return f'src="{{{{{token}}}}}"'

    template_html = DATA_URI_RE.sub(_replace, html_text)
    args.template.write_bytes(template_html.encode("utf-8"))
    (args.assets_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Created clean template: {args.template} ({len(template_html):,} bytes)")
    print(f"Extracted {len(manifest)} images into {args.assets_dir}/:")
    for token, fname in manifest.items():
        size = (args.assets_dir / fname).stat().st_size
        print(f"  {{{{{token}}}}} -> {fname} ({size:,} bytes)")


def _to_data_uri(img_path: Path) -> str:
    ext = img_path.suffix.lstrip(".").lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ("svg+xml" if ext == "svg" else ext)
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def cmd_build(args: argparse.Namespace) -> None:
    manifest_path = args.assets_dir / "manifest.json"
    if not args.template.exists() or not manifest_path.exists():
        raise SystemExit("Run `python build_report.py init --source <existing_report.html>` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Regenerate Figure 2 in the locked v5 layout when --csv is supplied
    if args.csv:
        fig2_path = args.assets_dir / manifest["FIG2_DATA_URI"]
        stats = render_fig2(args.csv, fig2_path, dpi=args.dpi)
        print(f"Regenerated {fig2_path} from {args.csv} (logged={stats['logged']}h, spillover={stats['spillover']}h)")

    out_html = args.template.read_bytes().decode("utf-8")
    for token, fname in manifest.items():
        placeholder = f"{{{{{token}}}}}"
        if placeholder not in out_html:
            print(f"Warning: placeholder {placeholder} not found in {args.template}")
            continue
        img_path = args.assets_dir / fname
        if not img_path.exists():
            raise SystemExit(f"Missing asset file: {img_path}")
        out_html = out_html.replace(placeholder, _to_data_uri(img_path))

    leftover = re.findall(r"\{\{FIG[0-9A-Z_]+\}\}", out_html)
    if leftover:
        raise SystemExit(f"Unresolved figure placeholders remain: {leftover}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(out_html.encode("utf-8"))
    print(f"Built self-contained HTML: {args.out} ({args.out.stat().st_size:,} bytes)")

    if args.pdf:
        try:
            import weasyprint
        except ImportError:
            raise SystemExit(
                "weasyprint is not installed in this venv. Install it with "
                "`pip install weasyprint` (needs native cairo/pango on Windows), or export a PDF "
                "with headless Edge: msedge --headless --print-to-pdf \"<out.html>\"."
            )
        weasyprint.HTML(filename=str(args.out)).write_pdf(str(args.pdf))
        print(f"Exported PDF: {args.pdf} ({args.pdf.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTML report unpacker and builder.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Unpack an existing HTML report into template + assets/.")
    p_init.add_argument("--source", type=Path, required=True, help="Existing v5/v6 HTML report.")
    p_init.add_argument("--template", type=Path, default=Path("report/assets/report_template.html"))
    p_init.add_argument("--assets-dir", type=Path, default=Path("report/assets"))
    p_init.set_defaults(func=cmd_init)

    p_build = sub.add_parser("build", help="Rebuild self-contained HTML from template + assets/.")
    p_build.add_argument("--template", type=Path, default=Path("report/assets/report_template.html"))
    p_build.add_argument("--assets-dir", type=Path, default=Path("report/assets"))
    p_build.add_argument("--csv", type=Path, default=None, help="If provided, regenerates Figure 2 from this CSV.")
    p_build.add_argument("--dpi", type=int, default=220, help="DPI for regenerated figures.")
    p_build.add_argument("--out", type=Path, required=True, help="Output self-contained HTML path.")
    p_build.add_argument("--pdf", type=Path, default=None, help="Optional PDF output path (requires weasyprint).")
    p_build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
