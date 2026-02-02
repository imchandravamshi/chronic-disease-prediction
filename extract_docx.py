
import sys
import subprocess

# Verify/Install python-docx
try:
    from docx import Document
except ImportError:
    print("Installing python-docx...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
    from docx import Document

def getText(filename):
    try:
        doc = Document(filename)
        fullText = []
        for para in doc.paragraphs:
            if para.text.strip():
                fullText.append(para.text)
        return '\n'.join(fullText)
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    content = getText('B3_FINAL.docx')
    with open('requirements.txt', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Extracted content to requirements.txt")
