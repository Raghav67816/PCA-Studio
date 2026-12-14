from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

def reconstruct(k: int, vectors: np.ndarray, centered_matrix: np.ndarray, image_m: np.ndarray):
    print(type(k))
    comp = vectors[:, :k]
    reduced_data = centered_matrix @ comp

    m = np.mean(image_m, axis=0)

    re_cons = reduced_data @ comp.T + m
    return np.clip(re_cons, 0, 255)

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
    img = img.convert("L")
    img_matrix = np.array(img)

    print(img_matrix)

    st.image(img_matrix, caption="Original Image")
    matrix_str = np.array2string(img_matrix, threshold=1000, max_line_width=80)

    left, center, right = st.columns([1, 2, 1])

    with center:
        with st.container(height="content", width="stretch", horizontal_alignment="center", vertical_alignment="center"):
            shape = img_matrix.shape
            st.code(matrix_str, language="text")
            st.caption(f"Image Matrix ({shape[0]} x {shape[1]})", text_alignment="center")


st.subheader("STEP 2: Centering the data")
st.text("Subtracting the image matrix with the mean")

if image is not None:
    mean = np.mean(img_matrix, axis=0)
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
     cov_matrix = np.cov(img_matrix, rowvar=False)
     rc_matrix_str = np.array2string(cov_matrix, threshold=1000, max_line_width=50)

     _, left, right, _ = st.columns([.5, 3, 3, .5], gap="large")
     with left:
        with st.container(height="content", width="stretch", horizontal_alignment="center"):
            shape = res_matrix.shape
            r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
            st.code(r_matrix_str, language="text")
            st.caption(f"Original Matrix ({shape[0]} x {shape[1]})", text_alignment="center")

     with right:
            with st.container(height="content", width="stretch", horizontal_alignment="center"):
                shape = res_matrix.shape
                r_matrix_str = np.array2string(res_matrix, threshold=1000, max_line_width=50)
                st.code(r_matrix_str, language="text")
                st.caption(f"Resultant Matrix ({shape[0]} x {shape[1]})", text_alignment="center")

     fig, ax = plt.subplots()
     vis = ax.imshow(cov_matrix, cmap="coolwarm")
     fig.colorbar(vis)

     with st.container(width="stretch", horizontal_alignment="center"):
          st.pyplot(fig, width=500)
          st.caption("Covariance Matrix", text_alignment="center")


st.subheader("Eigen Values & Eigen Vectors")

if image is not None:
    eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
    ev_text = np.array2string(eigen_values, precision=4, suppress_small=True, max_line_width=40)
    evec_text = np.array2string(eigen_vectors, precision=4, suppress_small=True, max_line_width=120)

    idx = np.argsort(eigen_values)[::-1]
    eigen_values = eigen_values[idx]
    eigen_vectors = eigen_vectors[:, idx]

    with st.container(width="stretch"):       
        left, right = st.columns([1, 2], gap="medium")
        with left:
            st.code(ev_text, language="text", width="stretch", height=300)
            st.caption("Eigen values", text_alignment="center", width="stretch")

        with right:
            st.code(evec_text, language="text", width="content", height=300)
            st.caption("Eigen vectors", text_alignment="center", width="stretch")

    fig, ax = plt.subplots()
    ax.set_title("Eigenvalues of Image Covariance Matrix")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Eigenvalue")
    vis = ax.plot(eigen_values, marker="o")

    with st.container(height=500, width="stretch", border=False, horizontal_alignment="center"):
        st.pyplot(fig, width=500)
        st.caption("Eigenvalue vs Principal Component", text_alignment="center")


st.subheader("Resultant Image")
st.text("Number of components (k) is directly proportional to quality of the image.")

@st.fragment
def render_image():

    k_val = st.slider(
        "Number of components (k)",
        min_value=1,
        max_value=int(eigen_vectors.shape[1])
    )

    re_const = reconstruct(k_val, eigen_vectors, res_matrix, img_matrix)

    fig, ax = plt.subplots()
    ax.set_title(f"Reconstructed Image with {k_val} components")
    ax.imshow(re_const, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
    with st.container(width="stretch", horizontal_alignment="center"):
        st.pyplot(fig, width=500)
    plt.close()

    buff = BytesIO()
    rec_img = Image.fromarray(
        np.clip(re_const, 0, 255).astype(np.uint8)
    )
    rec_img.save(buff, format="PNG")

    with st.container(width="stretch", horizontal_alignment="center"):
        st.download_button(
            label="Download Image",
            data=buff.getvalue(),
            file_name="reconstructed image.png",
            mime="image/png"
        )


if image is not None:
    render_image()
