import io
import zipfile

import albumentations as A
import numpy as np
import pandas as pd
import streamlit as st
import torch
from cellseg_models_pytorch.models.cellpose.cellpose_unet import cellpose_nuclei
from cellseg_models_pytorch.postproc.functional.cellpose.cellpose import (
    post_proc_cellpose,
)
from cellseg_models_pytorch.transforms.albu_transforms import MinMaxNormalization
from patch_inference import predict_large_image
from analysis import (
    build_summary_row,
    compute_stats,
    draw_classified_outlines,
    export_details,
    load_image,
    mask_filename,
    mask_to_bytes,
    render_instance_mask,
)

CKPT = "models/best.pt"
DEVICE = "cpu"
TRANSFORM = A.Compose([MinMaxNormalization(p=1.0)])

@st.cache_resource
def load_model():
    model = cellpose_nuclei(
        n_nuc_classes=2, enc_name="efficientnet_b3", enc_pretrain=False
    )
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"])
    model.to(DEVICE)
    model.eval()
    return model

@torch.inference_mode()
def predict(model, img_rgb):
    img_norm = TRANSFORM(image=img_rgb)["image"]
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    out = model(tensor)
    type_prob = torch.softmax(out["nuc"].type_map, dim=1)
    fg_prob = type_prob[0, 1].cpu().numpy()
    flow = out["nuc"].aux_map[0].cpu().numpy()
    instances = post_proc_cellpose(fg_prob > 0.5, flow, min_size=0)
    return instances

st.set_page_config(page_title="OrganoIDNet", layout="wide")
st.title("OrganoIDNet")
st.caption("If you use this application, please cite the OrganoIDNet paper: https://doi.org/10.1007/s13402-024-00958-2")

if "results" not in st.session_state:
    st.session_state.results = None

with st.form(key="analyze_form"):
    uploaded_files = st.file_uploader(
        "Upload organoid images (256\u00d7256 patches or larger, up to 2000px per side; up to 20)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
    )

    intensity_threshold = st.number_input(
        "Mean intensity threshold (0–255; at or above = Live; brightness proxy)",
        min_value=0, max_value=255, value=50, step=5,
    )

    submitted = st.form_submit_button("Analyze", use_container_width=True)

if submitted:
    st.session_state.results = None
    n_files = len(uploaded_files or [])
    if not 1 <= n_files <= 20:
        st.error("Upload between 1 and 20 images.")
        st.stop()

    prog = st.progress(0, text="Segmenting organoids...")
    summaries = []
    details = []
    zip_buf = io.BytesIO()
    name = ""
    try:
        model = load_model()

        def predict_fn(p):
            return predict(model, p)

        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for i, f in enumerate(uploaded_files):
                name = f.name
                img = load_image(f)

                def on_tile(d, t, name=name, i=i):
                    prog.progress((i + d / t) / n_files,
                                  text=f"{name} | tile {d}/{t}")

                instances = predict_large_image(
                    predict_fn, img, progress_callback=on_tile,
                )
                stats = compute_stats(instances, img, intensity_threshold)
                # Prefix batch filenames to avoid duplicate ZIP members.
                export_name = f"{i + 1:02d}_{name}" if n_files > 1 else name
                summaries.append(build_summary_row(export_name, stats))
                details.append(export_details(export_name, stats))
                mask_bytes = mask_to_bytes(instances)
                if n_files == 1:
                    st.session_state.results = {
                        "mode": "single", "name": name, "img": img,
                        "instances": instances, "stats_df": stats,
                        "mask_bytes": mask_bytes,
                    }
                else:
                    zf.writestr(mask_filename(name, i + 1), mask_bytes)
                    del img, instances, mask_bytes, stats
    except Exception as e:
        st.session_state.results = None
        st.error(f"Could not analyze {name}: {e}")
        st.stop()
    finally:
        prog.empty()

    csv = pd.concat(details, ignore_index=True).to_csv(index=False).encode()
    if n_files == 1:
        st.session_state.results.update({"summary": summaries, "csv": csv})
    else:
        st.session_state.results = {
            "mode": "multi", "summary": summaries, "csv": csv,
            "zip": zip_buf.getvalue(),
        }
    st.rerun()


if st.session_state.results is not None:
    r = st.session_state.results
    if r["mode"] == "single":
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(r["img"], caption="Input", width="stretch")
        with col2:
            st.image(render_instance_mask(r["instances"]),
                     caption="Instance mask", width="stretch")
        with col3:
            st.image(draw_classified_outlines(r["img"], r["stats_df"]),
                     caption="Overlay", width="stretch")

    st.subheader("Summary" if r["mode"] == "single" else "Per-image summary")
    st.dataframe(pd.DataFrame(r["summary"]), width="stretch", hide_index=True)
    if not any(row["Organoids"] for row in r["summary"]):
        st.warning("No organoids detected.")

    if r["mode"] == "single":
        st.subheader("Per-organoid details")
        display = r["stats_df"][["label", "area", "mean_intensity", "Status"]].copy()
        display.columns = ["ID", "Area (px²)", "Mean intensity", "Status"]
        st.dataframe(display, width="stretch", hide_index=True)
        st.download_button("Download instance mask as TIFF", r["mask_bytes"],
                           mask_filename(r["name"]), "image/tiff")
    else:
        st.download_button("Download all instance masks as ZIP", r["zip"],
                           "instance_masks.zip", "application/zip")
    st.download_button("Download organoid data as CSV", r["csv"],
                       "organoid_data.csv", "text/csv")
