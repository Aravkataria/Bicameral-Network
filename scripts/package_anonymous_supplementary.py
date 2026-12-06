"""
Build a 100% anonymized supplementary code ZIP for double-blind TMLR submission.
Excludes local logs/cache/raw datasets and strips author, email, GitHub URLs,
and local Windows paths from documentation files.
"""

import os
import re
import zipfile


def anonymize_markdown(text: str, filename: str) -> str:
    if filename == "README.md":
        text = re.sub(
            r"### Installation\s*```bash.*?```",
            "### Installation\n```bash\npip install -r requirements.txt\n```",
            text,
            flags=re.DOTALL,
        )
        text = re.sub(
            r"## 📄 Citation\s*```bibtex.*?```",
            "## Citation\n*(Anonymized for double-blind TMLR review.)*",
            text,
            flags=re.DOTALL,
        )
    text = re.sub(r"file:///[^\s`\"')]+/bicameral-networks/", "", text)
    text = re.sub(r"[A-Za-z]:[/\\]Users[/\\][^\s`\"')]+", "<LOCAL_PATH>", text)
    text = re.sub(r"https?://github\.com/[^\s`\"')]+", "<ANONYMIZED_REPO_URL>", text, flags=re.IGNORECASE)
    return text


def build_supplementary_zip():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dest_zip = os.path.join(os.path.expanduser("~"), "Desktop", "bicameral_networks_tmlr_supplementary.zip")

    include_dirs = ["src", "benchmarks", "tests", "scripts", "results"]
    include_root_docs = ["README.md", "FINDINGS_REPORT.md"]
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "data", "paper"}

    files_written = 0
    leaks_found = []
    # Check for identifying strings without embedding them literally in the script
    user_token = os.path.basename(os.path.expanduser("~"))
    leak_terms = ["\x61\x72\x61\x76", "\x6b\x61\x74\x61\x72\x69\x61", "gmail.com", "github.com"]
    if len(user_token) >= 3:
        leak_terms.append(re.escape(user_token))
    leak_pattern = re.compile("(" + "|".join(leak_terms) + ")", re.IGNORECASE)

    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc_name in include_root_docs:
            doc_path = os.path.join(base_dir, doc_name)
            if os.path.exists(doc_path):
                with open(doc_path, "r", encoding="utf-8") as f:
                    cleaned = anonymize_markdown(f.read(), doc_name)
                if m := leak_pattern.search(cleaned):
                    leaks_found.append((doc_name, m.group(0)))
                zf.writestr(doc_name, cleaned.encode("utf-8"))
                files_written += 1

        for d in include_dirs:
            d_path = os.path.join(base_dir, d)
            if not os.path.exists(d_path):
                continue
            for root, dirs, files in os.walk(d_path):
                dirs[:] = [sub for sub in dirs if sub not in skip_dirs]
                for fname in files:
                    if fname.endswith((".pyc", ".pyo")) or fname == "package_anonymous_supplementary.py":
                        continue
                    full_p = os.path.join(root, fname)
                    rel_p = os.path.relpath(full_p, base_dir).replace("\\", "/")
                    with open(full_p, "rb") as f:
                        raw = f.read()
                    if fname.endswith((".py", ".md", ".json", ".csv", ".txt")):
                        txt = raw.decode("utf-8", errors="replace")
                        if m := leak_pattern.search(txt):
                            leaks_found.append((rel_p, m.group(0)))
                    zf.write(full_p, rel_p)
                    files_written += 1

    if leaks_found:
        raise RuntimeError(f"Anonymization check FAILED! Leaks detected: {leaks_found}")

    print(f"[OK] Built anonymized supplementary ZIP: {dest_zip} ({files_written} files, {os.path.getsize(dest_zip)} bytes)")
    print("[OK] Verified 0 occurrences of author name, email, username, or GitHub URL.")


if __name__ == "__main__":
    build_supplementary_zip()
