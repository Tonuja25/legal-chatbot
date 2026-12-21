
import streamlit as st
from dotenv import load_dotenv
import os
import io
import re
from pypdf import PdfReader
import easyocr
import numpy as np

from PIL import Image
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# =====================================
# 1. Environment Setup
# =====================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")


# =====================================
# 2. Streamlit Configuration
# =====================================

st.set_page_config(
    page_title="Legal Vector Database",
    page_icon="⚖️",
    layout="centered"
)

st.title("Legal-AI Created Vector Database")

st.write("Upload Property, Crime and Accident PDF Documents")

st.divider()


# =====================================
# 3. Load EasyOCR Reader
# =====================================

@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(['en', 'bn'], gpu=False)


reader = load_ocr_reader()


# =====================================
# 4. Extract Image Text using OCR
# =====================================

def extract_image_text(image_bytes):

    try:

        image = Image.open(io.BytesIO(image_bytes))

        image = image.convert("RGB")

        image_array = np.array(image)

        results = reader.readtext(
            image_array,
            detail=0
        )

        extracted_text = "\n".join(results)

        return extracted_text

    except Exception as e:

        st.warning(f"OCR Error: {str(e)}")

        return ""


# =====================================
# 5. PDF Upload Categories
# =====================================

categories = [
    "property",
    "crime",
    "accident"
]

upload_files = {}

for category in categories:

    st.subheader(category.capitalize())

    upload_files[category] = st.file_uploader(
        f"Upload {category} PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key=category
    )


# =====================================
# 6. Create Vector Database Button
# =====================================

if st.button("Create Vector Database"):

    all_documents = []

    all_metadatas = []

    os.makedirs("extracted_image", exist_ok=True)

    # =====================================
    # 7. Process Uploaded PDF Files
    # =====================================

    for category in categories:

        for pdf_file in upload_files[category] or []:

            st.divider()

            st.write(f"Processing: {pdf_file.name}")

            try:

                pdf_document = PdfReader(pdf_file)

                pdf_name = os.path.splitext(pdf_file.name)[0]

                pdf_text = ""

                # =====================================
                # 8. Extract PDF Pages
                # =====================================

                for pageNumber, page in enumerate(pdf_document.pages):

                    st.write(f"Processing Page {pageNumber + 1}")

                    # Extract PDF Text

                    page_text = page.extract_text()

                    if page_text:

                        pdf_text += page_text + "\n"

                    # =====================================
                    # 9. Extract Images + OCR
                    # =====================================

                    for image_index, image_file in enumerate(page.images):

                        try:

                            image_byte = image_file.data

                            # Save Image

                            image_filename = (
                                f"{pdf_name}_{category}_"
                                f"page{pageNumber + 1}_"
                                f"Image{image_index + 1}_"
                                f"{os.path.basename(image_file.name)}"
                            )

                            image_path = os.path.join(
                                "extracted_image",
                                image_filename
                            )

                            with open(image_path, "wb") as output_images:

                                output_images.write(image_byte)

                            st.image(
                                image_path,
                                caption=(
                                    f"{pdf_file.name} - "
                                    f"Page {pageNumber + 1}"
                                )
                            )

                            # OCR Image Text

                            image_text = extract_image_text(image_byte)

                            if image_text and image_text.strip():

                                pdf_text += "\n" + image_text + "\n"

                                st.success(
                                    f"Image {image_index + 1} OCR Completed"
                                )

                        except Exception as e:

                            st.warning(f"Image Error: {str(e)}")

                # =====================================
                # 10. Save Extracted PDF Text
                # =====================================

                if pdf_text.strip():

                    all_documents.append(pdf_text)

                    all_metadatas.append({
                        "category": category,
                        "source": pdf_file.name
                    })

                    st.success(
                        f"{pdf_file.name} extracted successfully"
                    )

                    st.write("Category:", category)

                    st.write("Extracted Text Preview")

                    st.text(pdf_text[:1500])

                else:

                    st.warning(
                        f"No text found in {pdf_file.name}. "
                        "This PDF may contain scanned pages "
                        "or unsupported images."
                    )

            except Exception as e:

                st.error(f"PDF Processing Error: {str(e)}")


    # =====================================
    # 11. Text Splitting
    # =====================================

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    documents = []

    metadata_list = []

    for doc, metadata in zip(all_documents, all_metadatas):

        chunks = text_splitter.split_text(doc)

        for chunk in chunks:

            documents.append(chunk)

            metadata_list.append(metadata)


    # =====================================
    # 12. Create Vector Database
    # =====================================

    st.divider()

    if not documents:

        st.error(
            "No PDF text found. Cannot create vector database."
        )

    elif not api_key:

        st.error(
            "OPENAI_API_KEY not found. Please check your .env file."
        )

    else:

        st.success(
            f"Total Chunks created: {len(documents)}"
        )

        try:

            # OpenAI Embeddings

            embeddings = OpenAIEmbeddings(
                api_key=api_key,
                model="text-embedding-3-small"
            )

            # Create FAISS Vector Store

            vector_store = FAISS.from_texts(
                texts=documents,
                embedding=embeddings,
                metadatas=metadata_list
            )

            # Save Vector Database

            os.makedirs("vectorstore", exist_ok=True)

            vector_store.save_local("vectorstore")

            st.success(
                "Legal Vector Database Created Successfully!"
            )

            st.metric(
                "Total Documents",
                len(all_documents)
            )

            st.metric(
                "Total Chunks",
                len(documents)
            )

            st.write("Vector Database Location: vectorstore/")

            st.write("Extracted Image Location: extracted_image/")

        except Exception as e:

            st.error(f"Vector Database Error: {str(e)}")
