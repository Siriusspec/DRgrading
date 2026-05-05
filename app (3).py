"""
Diabetic Retinopathy Detection — HuggingFace Spaces Demo
=========================================================
Outputs (per uploaded fundus image):
  1. Graham-processed image  — shows what the model actually sees
  2. GradCAM overlay         — highlights regions driving the prediction
  3. Grade probability chart — softmax-style bar chart over 5 grades
"""

import os
import warnings
import numpy as np
import gradio as gr
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from huggingface_hub import hf_hub_download
warnings.filterwarnings("ignore")

from preprocess import preprocess_pil, preprocess_for_model
from model import GreenRegressor
from gradcam import ViTGradCAM

# ── Config ─────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "vit_green_best.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GRADE_LABELS = ["No DR\n(Grade 0)", "Mild\n(Grade 1)", "Moderate\n(Grade 2)",
                "Severe\n(Grade 3)", "Proliferative\n(Grade 4)"]
GRADE_COLORS = ["#2ECC71", "#F1C40F", "#E67E22", "#E74C3C", "#8E44AD"]

# ── Load model once ────────────────────────────────────────────────────
print(f"[app] Loading model on {DEVICE} …")

CHECKPOINT_PATH = hf_hub_download(
    repo_id="Siriusspec/retfound-greenaptos",
    filename="vit_green_best (2).pth"
)

model = GreenRegressor(checkpoint_path=CHECKPOINT_PATH)
model = model.to(DEVICE)
model.eval()
gradcam = ViTGradCAM(model)
print("[app] Model ready.")


# ── Inference helpers ──────────────────────────────────────────────────
def score_to_probs(score: float) -> np.ndarray:
    """
    Convert a continuous score in [0,4] to a soft probability distribution
    over the 5 APTOS grades using a triangular kernel.
    Each grade g gets weight exp(-|score - g| / 0.6); then normalise.
    """
    grades = np.arange(5, dtype=float)
    logits = -np.abs(score - grades) / 0.6
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()


def make_prob_chart(probs: np.ndarray, predicted_grade: int) -> plt.Figure:
    """Horizontal bar chart showing grade probabilities."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    y = np.arange(5)
    bars = ax.barh(y, probs * 100, color=GRADE_COLORS, height=0.6,
                   edgecolor="none")

    # Highlight predicted grade
    bars[predicted_grade].set_edgecolor("white")
    bars[predicted_grade].set_linewidth(2.0)

    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%", va="center", ha="left",
                color="white", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(GRADE_LABELS, color="white", fontsize=9)
    ax.set_xlabel("Probability (%)", color="#94a3b8", fontsize=9)
    ax.set_xlim(0, 115)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.grid(True, color="#1e293b", linewidth=0.8, linestyle="--")
    ax.set_axisbelow(True)

    ax.set_title("Grade probability distribution", color="white",
                 fontsize=11, pad=10, fontweight="normal")
    plt.tight_layout(pad=0.6)
    return fig


# ── Main inference function ────────────────────────────────────────────
def predict(pil_image: Image.Image):
    if pil_image is None:
        raise gr.Error("Please upload a retinal fundus image.")

    # 1. Preprocess
    original_384, graham_img = preprocess_pil(pil_image)
    input_tensor = preprocess_for_model(pil_image)  # (1, 3, 384, 384)

    # 2. Forward pass — score
    with torch.no_grad():
        score_no_grad = model(input_tensor.to(DEVICE)).item()

    # 3. GradCAM (needs grad)
    try:
        gradcam_overlay = gradcam.generate(input_tensor, graham_img)
    except Exception as e:
        print(f"[gradcam] Warning: {e}")
        gradcam_overlay = graham_img.copy()

    # 4. Grade & probabilities
    grade = GreenRegressor.score_to_grade(score_no_grad)
    label = GreenRegressor.grade_label(grade)
    probs = score_to_probs(score_no_grad)
    prob_fig = make_prob_chart(probs, grade)

    # 5. Summary text
    severity_emoji = ["✅", "🟡", "🟠", "🔴", "🟣"][grade]
    summary = (
        f"{severity_emoji}  **{label}**  (raw score: {score_no_grad:.3f} / 4.0)\n\n"
        f"{'⚠️  Referral recommended — please consult an ophthalmologist.' if grade >= 2 else '✔️  No urgent referral indicated based on this image.'}"
    )

    return Image.fromarray(graham_img), Image.fromarray(gradcam_overlay), prob_fig, summary


# ── Gradio UI ──────────────────────────────────────────────────────────
css = """
body { font-family: 'Inter', sans-serif; }
.gr-block.gr-box { border-radius: 12px; }
#title { text-align: center; }
#subtitle { text-align: center; color: #64748b; font-size: 0.95rem; margin-top: -0.5rem; }
#warning { background: #fef3cd; border-left: 4px solid #f59e0b; padding: 10px 14px;
           border-radius: 6px; font-size: 0.88rem; color: #78350f; }
"""

with gr.Blocks(title="DR Detection — RETFound-Green", css=css, theme=gr.themes.Base()) as demo:

    gr.HTML("""
      <h1 id='title'>🔬 Diabetic Retinopathy Detection</h1>
      <p id='subtitle'>RETFound-Green ViT · APTOS 2019 · Grades 0–4</p>
    """)

    gr.HTML("""
      <div id='warning'>
        <strong>⚠ Clinical disclaimer:</strong> This tool is a research prototype and
        <em>not</em> a certified medical device. Do not use for clinical decision-making
        without review by a qualified ophthalmologist.
      </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Upload fundus image",
                           height=320, sources=["upload", "clipboard"])
            run_btn = gr.Button("Analyse", variant="primary")

            gr.Examples(
                examples=[["examples/example_fundus.jpg"]] if os.path.exists("examples/example_fundus.jpg") else [],
                inputs=inp,
                label="Try an example",
            )

        with gr.Column(scale=2):
            summary_out = gr.Markdown(label="Prediction")
            with gr.Row():
                graham_out  = gr.Image(label="Graham-processed image\n(model input)", height=250)
                gradcam_out = gr.Image(label="GradCAM saliency\n(lesion regions)", height=250)
            prob_out = gr.Plot(label="Grade probability distribution")

    run_btn.click(
        fn=predict,
        inputs=inp,
        outputs=[graham_out, gradcam_out, prob_out, summary_out],
    )
    inp.change(
        fn=predict,
        inputs=inp,
        outputs=[graham_out, gradcam_out, prob_out, summary_out],
    )

    gr.HTML("""
      <div style='text-align:center; color:#94a3b8; font-size:0.82rem; margin-top:1.5rem;'>
        Model: RETFound-Green (vit_small_patch14_reg4_dinov2) fine-tuned on APTOS 2019 &nbsp;|&nbsp;
        GradCAM via last transformer block gradients &nbsp;|&nbsp;
        Preprocessing: Ben Graham illumination normalisation
      </div>
    """)


if __name__ == "__main__":
    demo.launch()
