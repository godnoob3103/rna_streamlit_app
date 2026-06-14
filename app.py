import streamlit as st
import pandas as pd
import numpy as np
import subprocess
import os
import shutil
import time
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as ob

# Set page config
st.set_page_config(
    page_title="🧬 RNA-seq Exon Cancer Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        color: #2c3e50;
    }
    
    .main-title {
        font-size: 3rem;
        background: linear-gradient(135deg, #6c5ce7, #a8a5e6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
        font-weight: 800;
    }
    
    .sub-title {
        font-size: 1.2rem;
        color: #7f8c8d;
        margin-top: 5px;
        margin-bottom: 30px;
        font-weight: 300;
    }
    
    /* Cards styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        transition: transform 0.3s ease;
        margin-bottom: 20px;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    /* Status indicators */
    .status-normal {
        background: linear-gradient(135deg, #1dd1a1, #10ac84);
        color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(26, 188, 156, 0.2);
    }
    
    .status-cancer {
        background: linear-gradient(135deg, #ff7675, #ee5253);
        color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(231, 76, 60, 0.2);
    }
    
    .status-text {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: 1px;
    }
    
    .prob-text {
        font-size: 1.4rem;
        font-weight: 400;
        opacity: 0.9;
        margin-top: 5px;
    }
    
    /* Code logs styling */
    .log-box {
        background-color: #1e272e;
        color: #ffffff;
        font-family: 'Courier New', Courier, monospace;
        padding: 15px;
        border-radius: 8px;
        height: 250px;
        overflow-y: scroll;
        font-size: 0.85rem;
        border: 1px solid #2f3640;
    }
    
    /* Sidebar styling */
    .css-163e838 {
        background-color: #f8f9fa;
    }
    
</style>
""", unsafe_allow_html=True)

# App directories and model paths
APP_DIR = Path("/mnt/c/Users/User/OneDrive/Documents/GitHub/rna_streamlit_app")
MODEL_PATH = APP_DIR / "model" / "svm_3exon_model.joblib"
DEMO_DATA_PATH = APP_DIR / "model" / "demo_data.csv"
DEFAULT_REF_DIR = "/home/tonkhao/reference"

# Load the SVM model
@st.cache_resource
def load_model_package():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at: {MODEL_PATH}. Please run the training script first.")
        return None
    return joblib.load(MODEL_PATH)

# Load the demo dataset
@st.cache_data
def load_demo_dataset():
    if not DEMO_DATA_PATH.exists():
        st.error(f"Demo dataset not found at: {DEMO_DATA_PATH}. Please run the demo data generator script first.")
        return None
    return pd.read_csv(DEMO_DATA_PATH)

model_package = load_model_package()
demo_df = load_demo_dataset()

# ----------------- Helper Functions for Pipeline Execution -----------------

def run_command_with_logging(cmd_args, log_placeholder, step_name):
    """Runs a shell command and yields lines to the Streamlit UI log box."""
    process = subprocess.Popen(
        cmd_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        shell=isinstance(cmd_args, str)
    )
    
    lines = []
    log_box_html = f"<div class='log-box' id='{step_name}_log'>"
    
    # Read output line by line as it is produced
    while True:
        line = process.stdout.readline()
        if not line and process.poll() is not None:
            break
        if line:
            lines.append(line.strip())
            # Keep only the last 50 lines to prevent memory overload in UI
            display_lines = lines[-50:]
            formatted_lines = "<br>".join(display_lines)
            log_placeholder.markdown(log_box_html + formatted_lines + "</div>", unsafe_allow_html=True)
            
    rc = process.poll()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd_args, output="\n".join(lines))
    return "\n".join(lines)

def extract_counts_from_output(filepath):
    """Extracts raw count values of the 3 exons from the featureCounts output file."""
    # Exon index indices: line number in featureCounts text = column_index + 3
    indices = {
        "exon_1": 620977,
        "exon_2": 316124,
        "exon_3": 741180
    }
    line_targets = {name: idx + 3 for name, idx in indices.items()}
    counts = {}
    
    with open(filepath, "r") as f:
        for line_num, line in enumerate(f, 1):
            for name, target in line_targets.items():
                if line_num == target:
                    parts = line.strip().split("\t")
                    # index 6 (the 7th item) is the count column
                    counts[name] = float(parts[6])
    return counts

# ----------------- SIDEBAR -----------------

with st.sidebar:
    st.image("https://img.icons8.com/color/96/dnaHelix.png", width=64)
    st.markdown("### 🧬 Analysis Panel")
    
    mode = st.radio(
        "Select Operation Mode:",
        ["Analyze FASTQ File", "Demo Dataset Explorer"]
    )
    
    st.markdown("---")
    
    if mode == "Analyze FASTQ File":
        st.markdown("##### 📁 Pipeline Configuration")
        seq_type = st.radio("Sequencing Type:", ["Paired-End", "Single-End"])
        
        # Reference genome configurations
        ref_dir = st.text_input("Genome Reference Folder:", DEFAULT_REF_DIR)
        
        star_index = Path(ref_dir) / "star_index"
        gtf_file = Path(ref_dir) / "Homo_sapiens.GRCh38.113.gtf"
        
        # Check references
        ref_ok = True
        if not star_index.exists():
            st.warning(f"STAR index not found in: {star_index}")
            ref_ok = False
        if not gtf_file.exists():
            st.warning(f"GTF file not found in: {gtf_file}")
            ref_ok = False
            
        if ref_ok:
            st.success("✅ References verified!")
        else:
            st.error("❌ Invalid reference folder.")
            
        st.markdown("---")
        st.markdown("##### 📄 FASTQ Upload")
        if seq_type == "Paired-End":
            fastq1 = st.file_uploader("Upload R1 FASTQ File (.fastq or .fastq.gz):", type=["fastq", "gz"])
            fastq2 = st.file_uploader("Upload R2 FASTQ File (.fastq or .fastq.gz):", type=["fastq", "gz"])
        else:
            fastq1 = st.file_uploader("Upload FASTQ File (.fastq or .fastq.gz):", type=["fastq", "gz"])
            fastq2 = None

    else:
        st.markdown("##### 🧪 Dataset Explorer")
        st.info("Explore the existing 103 samples (ERR & SRR) in the model's dataset. Run predictions on them instantly.")
        
        if demo_df is not None:
            # Dropdown for selecting demo samples
            sample_ids = demo_df["sample_id"].tolist()
            selected_sample = st.selectbox("Select a Demo Sample:", sample_ids)
            
            # Show the selected sample's clinical status from the file
            s_row = demo_df[demo_df["sample_id"] == selected_sample].iloc[0]
            true_label = "Cancer" if s_row["label"] == 1 else "Normal"
            st.markdown(f"**True Biological Diagnosis:** `{true_label}`")

# ----------------- MAIN PANEL -----------------

st.markdown("<h1 class='main-title'>🧬 RNA-seq Exon Cancer Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Leakage-Free SVM Classifier targeting 3 Key Exons directly from raw sequencing data</p>", unsafe_allow_html=True)

if model_package is None:
    st.stop()

# ----------------- MODE 1: ANALYZE FASTQ FILE -----------------

if mode == "Analyze FASTQ File":
    st.markdown("### 🔍 Run Sequence Analysis")
    
    upload_ok = fastq1 is not None and (seq_type == "Single-End" or fastq2 is not None)
    
    if not upload_ok:
        st.info("Please upload your raw FASTQ file(s) in the sidebar to begin the sequencing and classification pipeline.")
    else:
        st.success("Upload successful! Ready to run the pipeline.")
        
        # Analyze button
        if st.button("🚀 Run Analysis Pipeline", type="primary", use_container_width=True):
            if not ref_ok:
                st.error("Please configure the correct reference folder path in the sidebar first.")
                st.stop()
                
            run_id = f"run_{int(time.time())}"
            temp_dir = Path(f"/tmp/rna_app_{run_id}")
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            # Save files locally
            try:
                st.write("📂 Saving uploaded sequence files to temporary workspace...")
                f1_path = temp_dir / fastq1.name
                with open(f1_path, "wb") as f:
                    f.write(fastq1.getbuffer())
                
                if seq_type == "Paired-End" and fastq2 is not None:
                    f2_path = temp_dir / fastq2.name
                    with open(f2_path, "wb") as f:
                        f.write(fastq2.getbuffer())
                else:
                    f2_path = None
                    
                st.write("Workspace initialized successfully.")
                
                # --- STEP 1: fastp ---
                st.markdown("#### 1. Quality Control & Trimming (`fastp`)")
                step1_progress = st.progress(0)
                step1_log = st.empty()
                
                trimmed_r1 = temp_dir / "trimmed_1.fastq.gz"
                trimmed_r2 = temp_dir / "trimmed_2.fastq.gz"
                html_report = temp_dir / "report.html"
                json_report = temp_dir / "report.json"
                
                if seq_type == "Paired-End":
                    fastp_cmd = [
                        "fastp",
                        "-i", str(f1_path),
                        "-I", str(f2_path),
                        "-o", str(trimmed_r1),
                        "-O", str(trimmed_r2),
                        "-h", str(html_report),
                        "-j", str(json_report),
                        "--thread", "8"
                    ]
                else:
                    fastp_cmd = [
                        "fastp",
                        "-i", str(f1_path),
                        "-o", str(trimmed_r1),
                        "-h", str(html_report),
                        "-j", str(json_report),
                        "--thread", "8"
                    ]
                
                t0 = time.time()
                run_command_with_logging(fastp_cmd, step1_log, "fastp")
                step1_progress.progress(100)
                st.success(f"Trimming complete in {time.time() - t0:.2f} seconds!")
                
                # --- STEP 2: STAR Alignment ---
                st.markdown("#### 2. Genome Alignment (`STAR`)")
                step2_progress = st.progress(0)
                step2_log = st.empty()
                
                align_prefix = temp_dir / "aligned_"
                star_tmp = temp_dir / "STAR_tmp"
                
                # Check if input files are compressed (they are since fastp outputs .gz)
                read_files = [str(trimmed_r1)]
                if seq_type == "Paired-End":
                    read_files.append(str(trimmed_r2))
                    
                star_cmd = [
                    "STAR",
                    "--runThreadN", "8",
                    "--genomeDir", str(star_index),
                    "--readFilesIn"
                ] + read_files + [
                    "--readFilesCommand", "zcat",
                    "--outSAMtype", "BAM", "SortedByCoordinate",
                    "--outFileNamePrefix", str(align_prefix),
                    "--outSAMattributes", "NH", "HI", "AS", "NM",
                    "--outTmpDir", str(star_tmp)
                ]
                
                t0 = time.time()
                run_command_with_logging(star_cmd, step2_log, "star")
                step2_progress.progress(100)
                st.success(f"Alignment complete in {time.time() - t0:.2f} seconds!")
                
                # --- STEP 3: featureCounts ---
                st.markdown("#### 3. Exon Level Expression Counting (`featureCounts`)")
                step3_progress = st.progress(0)
                step3_log = st.empty()
                
                counts_file = temp_dir / "exon_counts.txt"
                bam_file = temp_dir / "aligned_Aligned.sortedByCoord.out.bam"
                
                fcounts_cmd = ["featureCounts", "-T", "8"]
                if seq_type == "Paired-End":
                    fcounts_cmd += ["-p", "-P", "-B"]
                
                fcounts_cmd += [
                    "-f", "-O",
                    "-a", str(gtf_file),
                    "-o", str(counts_file),
                    str(bam_file)
                ]
                
                t0 = time.time()
                run_command_with_logging(fcounts_cmd, step3_log, "featurecounts")
                step3_progress.progress(100)
                st.success(f"Counting complete in {time.time() - t0:.2f} seconds!")
                
                # --- STEP 4: Classification ---
                st.markdown("#### 4. Classification & Diagnosis (`SVM 3-Exons`)")
                
                # Extract counts
                raw_counts = extract_counts_from_output(counts_file)
                st.write("Extracted Raw Exon Counts:")
                st.json(raw_counts)
                
                # Run classification
                # Order: exon_1, exon_2, exon_3
                X_new = np.array([raw_counts["exon_1"], raw_counts["exon_2"], raw_counts["exon_3"]]).reshape(1, -1)
                X_log = np.log1p(X_new)
                
                # Scale
                scaler = model_package["scaler"]
                X_scaled = scaler.transform(X_log)
                
                # Predict
                clf = model_package["model"]
                pred = clf.predict(X_scaled)[0]
                proba = clf.predict_proba(X_scaled)[0]
                cancer_prob = proba[1]
                
                st.markdown("---")
                st.markdown("### 🏆 Diagnostic Output")
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    if pred == 1:
                        st.markdown(f"""
                        <div class='status-cancer'>
                            <div class='status-text'>CANCER DETECTED</div>
                            <div class='prob-text'>Cancer Probability: {cancer_prob * 100:.1f}%</div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class='status-normal'>
                            <div class='status-text'>NORMAL / NO CANCER</div>
                            <div class='prob-text'>Cancer Probability: {cancer_prob * 100:.1f}%</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                with col2:
                    # Plot expression levels
                    expr_df = pd.DataFrame({
                        "Exon": ["Exon 1 (Gene A)", "Exon 2 (Gene B)", "Exon 3 (Gene C)"],
                        "Raw Count": [raw_counts["exon_1"], raw_counts["exon_2"], raw_counts["exon_3"]],
                        "Log1p Transformed": X_log[0],
                        "Z-Score Scaled": X_scaled[0]
                    })
                    st.dataframe(expr_df, use_container_width=True)
                
                # 3D Visualizer
                if demo_df is not None:
                    st.markdown("#### 🗺️ Interactive Patient Cluster Positioning (3D)")
                    st.write("Below is where this sample (represented as a **★ red star**) sits in relation to the dataset's Cancer and Normal clusters.")
                    
                    # Create 3D plot
                    fig = ob.Figure()
                    
                    # Normal samples
                    norm_mask = demo_df["label"] == 0
                    fig.add_trace(ob.Scatter3d(
                        x=np.log1p(demo_df.loc[norm_mask, "exon_1"]),
                        y=np.log1p(demo_df.loc[norm_mask, "exon_2"]),
                        z=np.log1p(demo_df.loc[norm_mask, "exon_3"]),
                        mode='markers',
                        name='Normal Cluster',
                        marker=dict(size=4, color='steelblue', opacity=0.7)
                    ))
                    
                    # Cancer samples
                    canc_mask = demo_df["label"] == 1
                    fig.add_trace(ob.Scatter3d(
                        x=np.log1p(demo_df.loc[canc_mask, "exon_1"]),
                        y=np.log1p(demo_df.loc[canc_mask, "exon_2"]),
                        z=np.log1p(demo_df.loc[canc_mask, "exon_3"]),
                        mode='markers',
                        name='Cancer Cluster',
                        marker=dict(size=4, color='darkorange', opacity=0.7)
                    ))
                    
                    # New sample
                    fig.add_trace(ob.Scatter3d(
                        x=[X_log[0, 0]],
                        y=[X_log[0, 1]],
                        z=[X_log[0, 2]],
                        mode='markers',
                        name='Current Sample',
                        marker=dict(size=12, color='crimson', symbol='star', line=dict(color='white', width=2))
                    ))
                    
                    fig.update_layout(
                        scene=dict(
                            xaxis_title='Exon 1 (Log Count)',
                            yaxis_title='Exon 2 (Log Count)',
                            zaxis_title='Exon 3 (Log Count)'
                        ),
                        margin=dict(l=0, r=0, b=0, t=30),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
            except Exception as e:
                st.error(f"An error occurred during pipeline execution: {str(e)}")
            finally:
                # Clean up uploaded raw sequence files to save space
                st.write("🧹 Cleaning up large temporary sequence files...")
                try:
                    if f1_path.exists(): os.remove(f1_path)
                    if f2_path and f2_path.exists(): os.remove(f2_path)
                    if trimmed_r1.exists(): os.remove(trimmed_r1)
                    if trimmed_r2.exists(): os.remove(trimmed_r2)
                    st.write("Cleanup completed successfully.")
                except Exception as cleanup_err:
                    pass

# ----------------- MODE 2: DEMO DATASET EXPLORER -----------------

else:
    st.markdown("### 🧪 Demo Dataset Cluster Explorer")
    
    if demo_df is None:
        st.warning("Demo dataset could not be loaded.")
    else:
        # Load and run prediction
        s_row = demo_df[demo_df["sample_id"] == selected_sample].iloc[0]
        
        # Order: exon_1, exon_2, exon_3
        raw_vals = [s_row["exon_1"], s_row["exon_2"], s_row["exon_3"]]
        X_new = np.array(raw_vals).reshape(1, -1)
        X_log = np.log1p(X_new)
        
        # Scale
        scaler = model_package["scaler"]
        X_scaled = scaler.transform(X_log)
        
        # Predict
        clf = model_package["model"]
        pred = clf.predict(X_scaled)[0]
        proba = clf.predict_proba(X_scaled)[0]
        cancer_prob = proba[1]
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"#### 🏷️ Diagnostic Output for `{selected_sample}`")
            if pred == 1:
                st.markdown(f"""
                <div class='status-cancer'>
                    <div class='status-text'>CANCER DETECTED</div>
                    <div class='prob-text'>Cancer Probability: {cancer_prob * 100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='status-normal'>
                    <div class='status-text'>NORMAL / NO CANCER</div>
                    <div class='prob-text'>Cancer Probability: {cancer_prob * 100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("---")
            st.markdown(f"**Actual diagnosis of this sample:** `{'Cancer' if s_row['label'] == 1 else 'Normal'}`")
            if ("Cancer" if s_row["label"] == 1 else "Normal") == ("Cancer" if pred == 1 else "Normal"):
                st.success("✅ Prediction matches biological diagnosis!")
            else:
                st.error("❌ Prediction mismatch.")
                
        with col2:
            st.markdown("#### 📊 Selected Exon Expressions")
            # Create a dataframe showing raw, log, scaled
            expr_df = pd.DataFrame({
                "Exon": [
                    "Exon 1 (ENSG00000164266_620977)",
                    "Exon 2 (ENSG00000019169_316124)",
                    "Exon 3 (ENSG00000204305_741180)"
                ],
                "Raw Count": raw_vals,
                "Log1p Normalization": X_log[0],
                "Standard Scaled (Z-Score)": X_scaled[0]
            })
            st.dataframe(expr_df, use_container_width=True)
            
            # Bar chart comparing raw count vs dataset means
            st.markdown("##### Exon Raw Count Comparison")
            # Calculate mean expression for normal vs cancer
            normal_means = demo_df[demo_df["label"] == 0][["exon_1", "exon_2", "exon_3"]].mean()
            cancer_means = demo_df[demo_df["label"] == 1][["exon_1", "exon_2", "exon_3"]].mean()
            
            comp_df = pd.DataFrame({
                "Exon": ["Exon 1", "Exon 2", "Exon 3", "Exon 1", "Exon 2", "Exon 3", "Exon 1", "Exon 2", "Exon 3"],
                "Source": [
                    "This Sample", "This Sample", "This Sample",
                    "Dataset Normal Mean", "Dataset Normal Mean", "Dataset Normal Mean",
                    "Dataset Cancer Mean", "Dataset Cancer Mean", "Dataset Cancer Mean"
                ],
                "Value": raw_vals + list(normal_means.values) + list(cancer_means.values)
            })
            
            fig_bar = px.bar(
                comp_df,
                x="Exon",
                y="Value",
                color="Source",
                barmode="group",
                title="Raw Count compared with dataset subgroup averages",
                color_discrete_map={
                    "This Sample": "crimson",
                    "Dataset Normal Mean": "steelblue",
                    "Dataset Cancer Mean": "darkorange"
                }
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🗺️ 3D Patient Space Cluster Positioning")
        st.write("Explore how patients group in a 3D coordinates system formed by the log expression levels of the 3 exons. The selected patient is shown as a large **★ purple star**.")
        
        # Create 3D plot
        fig = ob.Figure()
        
        # Normal samples (excluding selected)
        norm_mask = (demo_df["label"] == 0) & (demo_df["sample_id"] != selected_sample)
        fig.add_trace(ob.Scatter3d(
            x=np.log1p(demo_df.loc[norm_mask, "exon_1"]),
            y=np.log1p(demo_df.loc[norm_mask, "exon_2"]),
            z=np.log1p(demo_df.loc[norm_mask, "exon_3"]),
            mode='markers',
            name='Normal Patients',
            marker=dict(size=5, color='steelblue', opacity=0.7),
            hovertext=demo_df.loc[norm_mask, "sample_id"]
        ))
        
        # Cancer samples (excluding selected)
        canc_mask = (demo_df["label"] == 1) & (demo_df["sample_id"] != selected_sample)
        fig.add_trace(ob.Scatter3d(
            x=np.log1p(demo_df.loc[canc_mask, "exon_1"]),
            y=np.log1p(demo_df.loc[canc_mask, "exon_2"]),
            z=np.log1p(demo_df.loc[canc_mask, "exon_3"]),
            mode='markers',
            name='Cancer Patients',
            marker=dict(size=5, color='darkorange', opacity=0.7),
            hovertext=demo_df.loc[canc_mask, "sample_id"]
        ))
        
        # Selected sample
        fig.add_trace(ob.Scatter3d(
            x=[X_log[0, 0]],
            y=[X_log[0, 1]],
            z=[X_log[0, 2]],
            mode='markers',
            name=f'Selected Sample: {selected_sample}',
            marker=dict(size=14, color='purple', symbol='star', line=dict(color='white', width=2)),
            hovertext=selected_sample
        ))
        
        fig.update_layout(
            scene=dict(
                xaxis_title='Exon 1 (Log Expression)',
                yaxis_title='Exon 2 (Log Expression)',
                zaxis_title='Exon 3 (Log Expression)'
            ),
            height=650,
            margin=dict(l=0, r=0, b=0, t=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------- SCIENTIFIC DETALS TAB -----------------

st.markdown("---")
with st.expander("📖 Scientific & Model Configuration Details"):
    st.markdown("""
    #### ⚙️ Feature & Coordinate Specifications
    The 3 key informative exons are selected based on high biological variance and dynamic diagnostic boundary robustness:
    * **Exon 1 (`ENSG00000164266_620977`):** Chromosome 5: coordinates `147,828,022 - 147,828,128` (Strand `-`, Length 107bp)
    * **Exon 2 (`ENSG00000019169_316124`):** Chromosome 2: coordinates `118,970,114 - 118,970,339` (Strand `+`, Length 226bp)
    * **Exon 3 (`ENSG00000204305_741180`):** Chromosome 6: coordinates `32,183,881 - 32,183,987` (Strand `-`, Length 107bp)
    
    #### 🛡️ Leakage-Free Validation (ไม่ใช้โมเดลที่โกง)
    Many bioinformatics classifiers suffer from **Distributional Data Leakage** because they apply batch correction (like ComBat) globally to the entire dataset before separating validation training/testing folds. 
    * **Global ComBat Overfitting**: When ComBat is run globally, test sample statistics are mixed into the training batch adjustments, giving an artificially high cross-validation score (e.g. Rule-based classifiers showing 98% accuracy but collapsing to 86% when validated correctly).
    * **Our Solution**: To prevent this leakage, this SVM (RBF) model is trained on **raw log1p exon counts** and standard-scaled directly. It does not use ComBat, ensuring that the model generalizes to new sequencing batches without requiring batch grouping.
    
    #### 📈 Performance Metrics
    Evaluated under **Leave-One-Out Cross Validation (LOO-CV)** on 103 clinical samples (56 Cancer, 47 Normal):
    * **Validation Accuracy:** `95.15%` (Only 5 misclassified samples out of 103)
    * **Sensitivity (True Positive Rate):** `94.64%`
    * **Specificity (True Negative Rate):** `95.74%`
    """)
