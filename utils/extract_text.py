import PyPDF2
import io

def extract_text_from_pdf_or_txt(uploaded_file):
    """Accepts a Streamlit UploadedFile or file-like object. Returns extracted text."""
    try:
        # check filename extension
        name = getattr(uploaded_file, 'name', None)
        if name and name.lower().endswith('.txt'):
            content = uploaded_file.getvalue().decode('utf-8', errors='ignore')
            return content
        # else assume PDF
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = []
        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
        return "\n".join(text)
    except Exception as e:
        # last resort: try reading bytes and decoding
        try:
            data = uploaded_file.getvalue()
            return data.decode('utf-8', errors='ignore')
        except Exception:
            return ""
