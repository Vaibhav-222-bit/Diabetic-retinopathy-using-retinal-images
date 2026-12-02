"""
Interactive Web Application for AI-Assisted Diabetic Retinopathy Screening.

Accessible from host Windows browser at:
    http://localhost:7860

Features:
  - Drag-and-drop retinal fundus image upload (or select sample cases)
  - 5-Class RMT-T severity prediction & confidence gauge
  - Visual Grad-CAM heatmap overlay with anatomical quadrant breakdown
  - Real-time semantic RAG medical knowledge retrieval from FAISS
  - Grounded clinical screening report synthesis
  - Instant PDF report download
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from inference import DRClassifier, DEFAULT_CHECKPOINT
from explainability import RMTGradCAM, create_heatmap_overlay
from rag_pipeline import DRKnowledgeRetriever
from report_generator import ReportGenerator
from pdf_report import create_screening_pdf

# Initialize models once
print("[App] Initializing RMT-T classifier...")
classifier = DRClassifier(checkpoint_path=DEFAULT_CHECKPOINT)
gradcam_engine = RMTGradCAM(classifier.model)

print("[App] Initializing FAISS RAG retriever...")
retriever = DRKnowledgeRetriever()
if not retriever.index_file.exists():
    retriever.build_index()

report_generator = ReportGenerator()


def process_fundus_image(
    input_image: Image.Image,
    patient_id: str = "PT-84291",
    exam_id: str = "EX-2026-DR",
) -> Tuple[str, dict, Image.Image, Image.Image, str, str, str]:
    """
    Runs the full end-to-end DR screening pipeline on the uploaded image.
    """
    if input_image is None:
        return (
            "Please upload or select a retinal fundus image.",
            {},
            None,
            None,
            "",
            "",
            None,
        )

    # 1. Inference
    pred_res = classifier.predict_image(input_image)
    pred_class = pred_res["predicted_class_name"]
    display_name = pred_res["display_name"]
    confidence = pred_res["confidence"]
    probs = pred_res["probabilities"]
    indicators = pred_res["screening_indicators"]

    # 2. Explainability (Grad-CAM)
    input_rgb = np.array(input_image.convert("RGB").resize((224, 224)))
    input_tensor = classifier.transform(input_image.convert("RGB")).unsqueeze(0).to(classifier.device)
    heatmap, _, _ = gradcam_engine.generate_heatmap(
        input_tensor, target_class_idx=pred_res["predicted_class_index"]
    )
    analysis = gradcam_engine.analyze_regions(heatmap)
    overlay_rgb = create_heatmap_overlay(input_rgb, heatmap)

    overlay_img = Image.fromarray(overlay_rgb)
    orig_img = Image.fromarray(input_rgb)

    # 3. RAG Retrieval
    findings_query = f"Attribution localized to {analysis['primary_region']} with {analysis['active_area_percentage']}% coverage"
    retrieved_chunks = retriever.retrieve_for_prediction(
        predicted_class_name=pred_class,
        confidence=confidence,
        visual_findings=findings_query,
        top_k=3,
    )

    # 4. Report Generation
    report_data = report_generator.generate_report(
        prediction_data=pred_res,
        explainability_data={"analysis": analysis},
        retrieved_knowledge=retrieved_chunks,
        patient_id=patient_id,
        exam_id=exam_id,
    )

    # 5. PDF Generation
    temp_dir = Path(tempfile.gettempdir()) / "dr_reports"
    temp_dir.mkdir(parents=True, exist_ok=True)

    orig_path = temp_dir / f"{patient_id}_original.png"
    overlay_path = temp_dir / f"{patient_id}_overlay.png"
    pdf_path = temp_dir / f"{patient_id}_{exam_id}_screening_report.pdf"

    orig_img.save(orig_path)
    overlay_img.save(overlay_path)

    create_screening_pdf(
        report_data=report_data,
        original_img_path=orig_path,
        overlay_img_path=overlay_path,
        output_pdf_path=pdf_path,
    )

    # Status summary banner
    status_md = (
        f"### **Prediction: {display_name}**\n"
        f"**Confidence:** `{confidence * 100:.1f}%` | "
        f"**Screening Status:** `{'⚠️ REFERABLE DR' if indicators['referable_dr'] else '✅ NON-REFERABLE'}` | "
        f"**Triage:** `{indicators['risk_category']}`"
    )

    # Explainability details
    expl_md = (
        f"**Primary Attention Zone:** `{analysis['primary_region']}`\n\n"
        f"**Active Lesion Coverage:** `{analysis['active_area_percentage']}%` of posterior pole\n\n"
        f"**Quadrant Distribution:**\n"
        f"- Superotemporal: `{analysis['regional_activation']['Superotemporal']:.3f}`\n"
        f"- Inferotemporal: `{analysis['regional_activation']['Inferotemporal']:.3f}`\n"
        f"- Central Macular: `{analysis['regional_activation']['Central Macular Zone']:.3f}`\n"
        f"- Superonasal: `{analysis['regional_activation']['Superonasal']:.3f}`\n"
        f"- Inferonasal: `{analysis['regional_activation']['Inferonasal']:.3f}`"
    )

    # Grounded RAG knowledge markdown
    rag_md = "### **Grounded Medical Evidence (Retrieved via FAISS RAG)**\n"
    for i, chk in enumerate(retrieved_chunks, 1):
        rag_md += (
            f"\n> **[{i}] {chk['section']}** *(Source: `{chk['source']}` | Relevance: `{chk['similarity_score']:.3f}`)*\n\n"
            f"{chk['text']}\n\n---\n"
        )

    # Probability dictionary formatted for Label component
    prob_dict = {k: float(v) for k, v in probs.items()}

    return (
        status_md,
        prob_dict,
        orig_img,
        overlay_img,
        expl_md,
        rag_md,
        str(pdf_path),
    )


def answer_rag_question(question: str) -> str:
    """Answer an interactive clinical question using only retrieved evidence."""
    if not question or not question.strip():
        return "Enter a question about DR grading, screening, follow-up, or referral."
    chunks = retriever.retrieve(question.strip(), top_k=4)
    if not chunks:
        return "No relevant evidence was retrieved from the local clinical knowledge base."
    lines = ["### Retrieved clinical evidence"]
    for index, chunk in enumerate(chunks, 1):
        lines.append(
            f"\n**{index}. {chunk.get('section', 'Reference')}** "
            f"(`{chunk.get('source', 'Clinical reference')}`, "
            f"similarity `{chunk.get('similarity_score', 0.0):.3f}`)\n\n"
            f"{chunk.get('text', '')}"
        )
    lines.append(
        "\n\n> This is evidence retrieval, not a diagnosis. Confirm clinical "
        "decisions with a qualified eye-care professional."
    )
    return "\n".join(lines)


# Find sample images if available
sample_images = []
sample_dir = PROJECT_ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images"
if sample_dir.exists():
    for sub in ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]:
        folder = sample_dir / sub
        if folder.exists():
            files = list(folder.glob("*.png"))
            if files:
                sample_images.append(str(files[0]))

# Build Gradio UI
with gr.Blocks(title="AI Diabetic Retinopathy Screening & Reporting") as demo:
    gr.Markdown(
        """
        # 👁️ AI-Assisted Diabetic Retinopathy (DR) Screening & Explainability System
        **RMT-T Deep Learning Classifier** • **Grad-CAM Visual Heatmaps** • **FAISS Semantic RAG** • **Automated PDF Reports**
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Retinal Fundus Photograph")
            with gr.Row():
                patient_id = gr.Textbox(value="PT-84291", label="Patient ID")
                exam_id = gr.Textbox(value="EX-2026-DR", label="Exam ID")

            analyze_btn = gr.Button("🔍 Run AI Screening Analysis", variant="primary", size="lg")

            if sample_images:
                gr.Examples(
                    examples=[[img] for img in sample_images[:5]],
                    inputs=[image_input],
                    label="Sample APTOS Images (Click to Test)",
                )

        with gr.Column(scale=2):
            status_output = gr.Markdown("### Upload an image and click 'Run AI Screening Analysis'")
            prob_output = gr.Label(num_top_classes=5, label="5-Class Severity Probability Distribution")

            with gr.Row():
                orig_preview = gr.Image(label="Original Preprocessed Fundus (224×224)", interactive=False)
                overlay_preview = gr.Image(label="Grad-CAM Saliency Attribution Overlay", interactive=False)

            with gr.Accordion("🔬 Detailed Explainability & Quadrant Localization", open=True):
                expl_output = gr.Markdown()

            with gr.Accordion("📚 Grounded Clinical Knowledge (RAG Evidence)", open=False):
                rag_output = gr.Markdown()

            pdf_download = gr.File(label="📄 Download Clinical PDF Screening Report")

            with gr.Accordion("💬 Ask the clinical RAG knowledge base", open=False):
                rag_question = gr.Textbox(
                    label="Question",
                    placeholder="What follow-up is recommended for severe NPDR?",
                )
                rag_ask_btn = gr.Button("Retrieve grounded answer")
                rag_answer = gr.Markdown()

    analyze_btn.click(
        fn=process_fundus_image,
        inputs=[image_input, patient_id, exam_id],
        outputs=[
            status_output,
            prob_output,
            orig_preview,
            overlay_preview,
            expl_output,
            rag_output,
            pdf_download,
        ],
    )
    rag_ask_btn.click(
        fn=answer_rag_question,
        inputs=[rag_question],
        outputs=[rag_answer],
    )


if __name__ == "__main__":
    # Listen on 0.0.0.0 so it is accessible seamlessly from the Windows host
    print("[App] Launching Gradio Web Server on http://0.0.0.0:7860 ...")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
