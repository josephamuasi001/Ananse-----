"""Build the files to upload to Sakai into submission/ (Word, PDF and ZIP).

Run from the repo root, after `python evaluation/make_tables.py` and `python docs/make_figures.py`:
    python docs/build_submission.py

Needs: pypandoc_binary (Markdown -> Word) and docs/reference.docx (from docs/make_reference_docx.py). For PDFs it also uses Microsoft Word on Windows.
Without Word, open each .docx and use File -> Save As -> PDF.
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "submission"

FILES = {
    "01_Final_Report": "01_Final_Report.md",
    "04_Data_Datasheet": "04_Data_Datasheet.md",
    "05_Model_or_System_Card": "05_System_Card.md",
    "06_Demonstration_Script": "06_Demo_Script.md",
    "07_Team_Contribution_and_AI_Use_Log": "07_Team_Contribution_and_AI_Use_Log.md",
    "08_Research_Summary": "08_Research_Summary.md",
    "G##_M2_Proposal_and_Design": "M2_Proposal_and_Design.md",
    "G##_M3_Baseline_and_Test_Set": "M3_Baseline_and_Test_Set.md",
    "G##_M4_Prototype_and_Revision": "M4_Prototype_and_Revision.md",
}

ARTEFACTS = [
    "evaluation/test_case_ids.csv", "evaluation/make_tables.py",
    "results/test_predictions.csv", "results/summary.json", "results/classification_report.csv",
    "results/agent_action_counts.csv", "results/precision_coverage_test.csv",
    "results/precision_coverage_test.png", "results/confusion_matrix_normalised.png",
    "results/confusion_matrix_counts.png", "results/PROGRESS_NOTES.md",
    "results/baseline_test_predictions.csv", "results/baseline_test_summary.json",
    "results/traced_cases.json",
    "data/splits.csv", "data/class_counts.csv", "data/removed_duplicates.csv",
    "models/threshold.json", "config.json", "docs/make_figures.py",
    "docs/figures/architecture.png", "docs/figures/agent_loop.png",
    "notebooks/05_evaluate.ipynb", "notebooks/06_baseline_and_traces.ipynb",
]


def to_docx(md_path, docx_path):
    pypandoc.convert_file(
        str(md_path), "docx", outputfile=str(docx_path),
        extra_args=["--resource-path", f"{ROOT}{';' if sys.platform == 'win32' else ':'}{DOCS}",
                    "--standalone", "--reference-doc", str(DOCS / "reference.docx")],
    )


def word_to_pdf(docx_files):
    """Convert with Microsoft Word (Windows only). Returns True if it worked."""
    if sys.platform != "win32" or not docx_files:
        return False
    lines = ["$w = New-Object -ComObject Word.Application", "$w.Visible = $false"]
    for d in docx_files:
        pdf = d.with_suffix(".pdf")
        lines += [f"$doc = $w.Documents.Open('{d}')",
                  "$doc.TablesOfContents | ForEach-Object { $_.Update() }",
                  f"$doc.SaveAs([ref] '{pdf}', [ref] 17)", "$doc.Close()"]
    lines.append("$w.Quit()")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "; ".join(lines)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("Word PDF export failed:", r.stderr[:500])
    return r.returncode == 0


def main():
    OUT.mkdir(exist_ok=True)
    docx_files = []
    for name, src in FILES.items():
        target = OUT / f"{name}.docx"
        to_docx(DOCS / src, target)
        docx_files.append(target)
        print("wrote", target.name)

    if word_to_pdf(docx_files):
        print("PDFs written with Microsoft Word")

    with zipfile.ZipFile(OUT / "03_Experiment_Artefacts.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for rel in ARTEFACTS:
            p = ROOT / rel
            if p.exists():
                z.write(p, rel)
            else:
                print("  (not yet available, skipped):", rel)
    print("wrote 03_Experiment_Artefacts.zip")

    # Clean source snapshot of what is committed in git (no .venv, no logs, no secrets).
    src_zip = OUT / "02_Source_Code.zip"
    r = subprocess.run(["git", "archive", "--format=zip", "-o", str(src_zip), "HEAD"], cwd=ROOT)
    print("wrote 02_Source_Code.zip (last commit)" if r.returncode == 0 else "git archive failed")

    shutil.copy(DOCS / "06_Demo_Script.md", OUT / "06_Demonstration_Script.md")


if __name__ == "__main__":
    main()
