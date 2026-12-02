"""
Master End-to-End Diabetic Retinopathy Screening & Explainable Reporting Pipeline.

Executes the full clinical workflow:
  1. APTOS Retinal Fundus Image Preprocessing
  2. RMT-T Deep Retentive Vision Model Inference (5-class DR severity)
  3. High-Sensitivity Screening Triage (Any DR vs Referable DR flags)
  4. Explainability (Grad-CAM Salience Heatmap & Quadrant Attention Analysis)
  5. Semantic Medical Knowledge Retrieval (FAISS RAG over clinical guidelines)
  6. Structured Screening Report Synthesis (Prediction + Evidence + Knowledge)
  7. Automated PDF Report Generation with visual evidence and clinical recommendations

Usage:
  python src/run_pipeline.py --image data/raw/gaussian_filtered_images/gaussian_filtered_images/Moderate/000c1434d8d7.png
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from inference import DRClassifier, DEFAULT_CHECKPOINT
from explainability import generate_explanation_asset
from rag_pipeline import DRKnowledgeRetriever, format_retrieved_context_for_prompt
from report_generator import ReportGenerator
from pdf_report import create_screening_pdf


def run_pipeline(
    image_path: Path,
    patient_id: str = "PT-84291",
    exam_id: str = "EX-2026-DR",
    output_dir: Path = PROJECT_ROOT / "reports",
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
) -> Path:
    start_time = time.time()
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("AI-ASSISTED DIABETIC RETINOPATHY SCREENING & REPORTING PIPELINE")
    print("=" * 80)
    print(f"Input Retinal Image: {image_path}")
    print(f"Patient ID:          {patient_id}")
    print(f"Exam ID:             {exam_id}")
    print(f"Output Directory:    {output_dir}")
    print()

    # ---------------------------------------------------------
    # STAGE 1 & 2: RMT-T Model Inference
    # ---------------------------------------------------------
    print("[1/5] Running RMT-T Vision Model Classification...")
    classifier = DRClassifier(checkpoint_path=checkpoint_path)
    pred_result = classifier.predict_image(image_path)

    pred_class = pred_result["predicted_class_name"]
    display_name = pred_result["display_name"]
    confidence = pred_result["confidence"]
    indicators = pred_result["screening_indicators"]

    print(f"      -> Predicted Severity: {display_name}")
    print(f"      -> Model Confidence:   {confidence * 100:.2f}%")
    print(f"      -> Any DR Detected:    {indicators['any_dr_detected']}")
    print(f"      -> Referable DR Flag:  {indicators['referable_dr']}")
    print(f"      -> Triage Priority:    {indicators['risk_category']}")

    # ---------------------------------------------------------
    # STAGE 3: Explainability & Grad-CAM Heatmap
    # ---------------------------------------------------------
    print("\n[2/5] Generating Grad-CAM Attribution Heatmap & Quadrant Analysis...")
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    expl_result = generate_explanation_asset(
        image_path=image_path,
        model=classifier.model,
        device=classifier.device,
        output_dir=assets_dir,
        target_class_idx=pred_result["predicted_class_index"],
    )

    analysis = expl_result["analysis"]
    print(f"      -> Predominant Active Zone: {analysis['primary_region']}")
    print(f"      -> Active Area Coverage:    {analysis['active_area_percentage']}%")
    print(f"      -> Visual Heatmap Saved:    {expl_result['paths']['overlay']}")

    # ---------------------------------------------------------
    # STAGE 4: Semantic RAG Medical Knowledge Retrieval
    # ---------------------------------------------------------
    print("\n[3/5] Querying FAISS Medical Knowledge Base (RAG)...")
    retriever = DRKnowledgeRetriever()

    findings_query = f"Attribution localized to {analysis['primary_region']} with {analysis['active_area_percentage']}% coverage"
    retrieved_chunks = retriever.retrieve_for_prediction(
        predicted_class_name=pred_class,
        confidence=confidence,
        visual_findings=findings_query,
        top_k=3,
    )

    print(f"      -> Retrieved {len(retrieved_chunks)} clinical evidence chunks:")
    for rank, chk in enumerate(retrieved_chunks, 1):
        print(f"         [{rank}] {chk['source']} -> {chk['section']} (Similarity: {chk['similarity_score']:.3f})")

    # ---------------------------------------------------------
    # STAGE 5: Structured Screening Report Generation
    # ---------------------------------------------------------
    print("\n[4/5] Synthesizing Structured Medical Screening Report...")
    generator = ReportGenerator()
    report_dict = generator.generate_report(
        prediction_data=pred_result,
        explainability_data=expl_result,
        retrieved_knowledge=retrieved_chunks,
        patient_id=patient_id,
        exam_id=exam_id,
    )

    json_report_path = output_dir / f"{patient_id}_{exam_id}_report.json"
    with open(json_report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)
    print(f"      -> JSON Report saved: {json_report_path}")

    # ---------------------------------------------------------
    # STAGE 6: Automated PDF Generation
    # ---------------------------------------------------------
    print("\n[5/5] Generating Clinical PDF Screening Report...")
    pdf_report_path = output_dir / f"{patient_id}_{exam_id}_screening_report.pdf"

    create_screening_pdf(
        report_data=report_dict,
        original_img_path=expl_result["paths"]["original"],
        overlay_img_path=expl_result["paths"]["overlay"],
        output_pdf_path=pdf_report_path,
    )

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Execution Time:      {elapsed:.2f} seconds")
    print(f"Final PDF Document:  {pdf_report_path}")
    print(f"Structured JSON:     {json_report_path}")
    print(f"Heatmap Overlay:     {expl_result['paths']['overlay']}")
    print("=" * 80)

    return pdf_report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End DR Screening Pipeline")
    parser.add_argument("--image", type=str, default=None, help="Path to input retinal image")
    parser.add_argument("--patient_id", type=str, default="PT-84291", help="Patient identifier")
    parser.add_argument("--exam_id", type=str, default="EX-2026-DR", help="Examination identifier")
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    # If no image provided, pick a sample from dataset
    if args.image is None:
        sample_folder = PROJECT_ROOT / "data/raw/gaussian_filtered_images/gaussian_filtered_images/Moderate"
        samples = list(sample_folder.glob("*.png"))
        if not samples:
            raise FileNotFoundError(f"No sample images found in {sample_folder}")
        chosen_image = samples[0]
        print(f"No --image argument provided. Using dataset sample: {chosen_image}")
    else:
        chosen_image = Path(args.image)

    run_pipeline(
        image_path=chosen_image,
        patient_id=args.patient_id,
        exam_id=args.exam_id,
        output_dir=Path(args.output_dir),
        checkpoint_path=Path(args.checkpoint),
    )
