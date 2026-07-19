import os
import tempfile
from pathlib import Path
from pypdf import PdfReader

from langchain_core.documents import Document

from dotenv import load_dotenv
load_dotenv()

def load_text_file(file_path: str | None = None) -> list[Document]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"Hello, this is a sample text file.\nThis file is used to demo.")
        temp_file_path = temp_file.name

    try:
        path = Path(file_path or temp_file_path)
        documents = [
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": str(path)},
            )
        ]

        for doc in documents:
            print(doc.page_content)
            print(doc.metadata)

        return documents

    finally:
        os.remove(temp_file_path)


def load_pdf_file(pdf_path: str):
    path = Path(pdf_path)
    reader = PdfReader(path)

    documents = []

    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        documents.append(
            Document(
                page_content=text,
                metadata = {
                    "source": str(path),
                    "page": page_index,
                } 
            ),
        )

    return documents


def docling_pdf_loader(pdf_path: str):
    path = Path(pdf_path)
    from langchain_docling.loader import DoclingLoader
    
    loader = DoclingLoader(file_path=path)
    documents = loader.load()

    return documents



if __name__ == "__main__":
    docs = docling_pdf_loader("./docs/langchain_de  mo.pdf")
    print(len(docs))
    print(docs[0].page_content)
    print(docs[0].metadata)