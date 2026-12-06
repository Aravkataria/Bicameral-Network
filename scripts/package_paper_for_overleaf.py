"""
Package Paper 1 as a self-contained Overleaf ZIP file (including TMLR style files).
"""

import os
import zipfile


def package_overleaf():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    dest_zip_desktop = os.path.join(os.path.expanduser("~"), "Desktop", "bicameral_networks_overleaf.zip")
    dest_zip_paper = os.path.join(paper_dir, "bicameral_networks_overleaf.zip")

    required_root_files = [
        "main.tex",
        "references.bib",
        "tmlr.sty",
        "tmlr.bst",
        "fancyhdr.sty",
        "math_commands.tex",
    ]
    fig_dir = os.path.join(paper_dir, "figures")

    image_files = []
    for root, _, files in os.walk(fig_dir):
        for f in files:
            if f.endswith((".png", ".pdf", ".jpg", ".eps")):
                full_p = os.path.join(root, f)
                rel_p = os.path.relpath(full_p, paper_dir)
                image_files.append((full_p, rel_p, f))

    for zip_path in [dest_zip_desktop, dest_zip_paper]:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            added_paths = set()
            for fname in required_root_files:
                fpath = os.path.join(paper_dir, fname)
                if os.path.exists(fpath):
                    zf.write(fpath, fname)
                    added_paths.add(fname)

            for full_p, rel_p, f_name in image_files:
                norm_rel = rel_p.replace("\\", "/")
                if norm_rel not in added_paths:
                    zf.write(full_p, norm_rel)
                    added_paths.add(norm_rel)

                # Flat copy at root for LaTeX simple inclusion
                if f_name not in added_paths:
                    zf.write(full_p, f_name)
                    added_paths.add(f_name)

        print(f"[OK] Successfully built self-contained Overleaf ZIP: {zip_path} ({os.path.getsize(zip_path)} bytes)")


if __name__ == "__main__":
    package_overleaf()
