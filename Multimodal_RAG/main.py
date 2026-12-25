

from langchain_community.document_loaders import PyMuPDFLoader
import pymupdf, os, base64  


#conver pdf to images
def pdf_to_images(file_path = None):
    if not file_path:
        return "File path required..."

    docs = pymupdf.open(file_path)  #Open the pdf file
    pages = len(docs)

    urls , pngs = [] , []    #image's base64 data url , image's priginal png bytes
    for i in range(pages):
        page = docs[i]
        png = page.get_pixmap().tobytes("png") # generate the visual representation of pdf page and convert into png format and return bytes
        b64 = base64.b64encode(png).decode()  # encode the base64 binary data into string

        url = f"data:image/png;base64,{b64}"

        urls.append(url)
        pngs.append(png)

    return urls, pngs

page_urls , page_pngs = pdf_to_images("data/Cricketers.pdf")
print(page_pngs[0])