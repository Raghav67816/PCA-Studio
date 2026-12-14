import numpy as np
from PIL import Image
import streamlit as st

TITLE = "PCA Studio"
DESC = "An application of matrices in artificial intelligence and computer science."

st.title(TITLE)
st.set_page_config(TITLE, layout="wide")

st.text(body=DESC)

# step 1 - upload and image
st.subheader("STEP 1 - Upload an Image")
st.text("Upload a custom image or use the default one")

image = st.file_uploader(label="Upload an Image File", type="image/*")

img_matrix = None

if image is not None:
    img = Image.open(image)
    img_matrix = np.array(img)

    print(img_matrix)

    st.image(img_matrix, caption="Original Image")
    matrix_str = np.array2string(img_matrix, threshold=1000, max_line_width=80)

    left, center, right = st.columns([1, 2, 1])

    with center:
            
        with st.container(height="content", width="content", horizontal_alignment="center", vertical_alignment="center"):
            shape = img_matrix.shape
            st.code(matrix_str, language="text")
            st.caption(f"Image Matrix ({shape[0]} x {shape[1]})", text_alignment="center")


st.subheader("STEP 2: Centering the data")
st.text("Subtracting the image matrix with the mean")

if image is not None:
    mean = np.mean(img_matrix)
    res_matrix = img_matrix - mean

    _, left, right, _ = st.columns([.5, 3, 3, .5], gap="large")

    with left:
        with st.container(height="content", width="stretch", horizontal_alignment="center"):
            shape = img_matrix.shape
            r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
            st.code(r_matrix_str, language="text")
            st.caption(f"Original Matrix ({shape[0]} x {shape[1]})", text_alignment="center")

    with right:
            with st.container(height="content", width="stretch", horizontal_alignment="center"):
                shape = res_matrix.shape
                r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
                st.code(r_matrix_str, language="text")
                st.caption(f"Resultant Matrix ({shape[0]} x {shape[1]})", text_alignment="center")

st.subheader("STEP 3: Calculating Covariance")
st.text("Calculate the covariance to determine the relation of two variables with each other.")

if image is not None:
     cov_matrix = np.cov(img_matrix)
     rc_matrix_str = np.array2string(cov_matrix, threshold=1000, max_line_width=50)

     _, left, right, _ = st.columns([.5, 3, 3, .5], gap="large")
     with left:
        with st.container(height="content", width="stretch", horizontal_alignment="center"):
            shape = res_matrix.shape
            r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
            st.code(r_matrix_str, language="text")
            st.caption(f"Resultant Matrix ({shape[0]} x {shape[1]})", text_alignment="center")

     with right:
            with st.container(height="content", width="stretch", horizontal_alignment="center"):
                shape = res_matrix.shape
                r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
                st.code(r_matrix_str, language="text")
                st.caption(f"Resultant Matrix ({shape[0]} x {shape[1]})", text_alignment="center")
