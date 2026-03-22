import pdfplumber, sys
sys.stdout.reconfigure(encoding='utf-8')
path = r'c:\学习资料\研1\mini3\prompt engineering\final project\Replicate\17630_final_project.pdf'
with pdfplumber.open(path) as pdf:
    for i, page in enumerate(pdf.pages):
        print(f"\n===== PAGE {i+1} =====")
        print(page.extract_text() or "(no text)")
