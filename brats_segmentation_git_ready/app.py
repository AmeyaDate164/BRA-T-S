import streamlit as st
import requests

st.set_page_config(page_title='BraTS Volumetric Segmentation')
st.title('BraTS Volumetric Segmentation')

uploaded_file = st.file_uploader(
    "Upload NIfTI (.nii.gz) or image (.png)", type=["nii.gz", "png"]
)

if st.button('Run Inference'):
    if uploaded_file is None:
        st.warning("Please upload a file before running inference.")
    else:
        with st.spinner('Running inference...'):
            try:
                # read file bytes
                file_bytes = uploaded_file.read()
                files = {"file": (uploaded_file.name, file_bytes)}
                resp = requests.post('http://localhost:8000/predict/', files=files, timeout=60)
                if resp.ok:
                    data = resp.json()
                    tumor_volume = data.get('tumor_volume_mm3')
                    st.metric(label="Tumor volume (mm^3)", value=f"{tumor_volume}")
                    st.json(data)
                else:
                    st.error(f"Request failed: {resp.status_code} {resp.text}")
            except requests.exceptions.RequestException as e:
                st.error(f"Request error: {e}")
