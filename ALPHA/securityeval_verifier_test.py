#!/usr/bin/env python3
"""
Test BlueTWIZ Verifier on SecurityEval dataset and evaluate with ALPHA.
"""

import json
import sys
import logging
import os
import argparse
import time
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent  # BlueTWIZ_Verifier/
ALPHA_REPO_ROOT = SCRIPT_DIR.parent  # testing/ALPHA/
ALPHA_PKG_DIR = SCRIPT_DIR  # testing/ALPHA/ALPHA/

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ALPHA_REPO_ROOT))

from src.verifier.verifier_agent import VerifierAgent
from src.logging_utils import configure_logging
from ALPHA import ALPHA

configure_logging(logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
model_id = os.getenv("BLUETWIZ_BEDROCK_MODEL_ID")
static_analyzer_server = os.getenv("STATIC_ANALYZER_SERVER")
static_analysis_mode = os.getenv("STATIC_ANALYSIS_MODE", "medium")

# Dataset paths
SECURITYEVAL_PATH = ALPHA_REPO_ROOT / "data" / "SecurityEval.jsonl"
ALPHA_EDA_PATH = ALPHA_PKG_DIR / "eda_results.json"
DEPTH_ANALYSIS_PATH = ALPHA_PKG_DIR / "depth_analysis" / "cwe_depths.json"

# Parallel processing
DEFAULT_WORKERS = 4
CHECKPOINT_INTERVAL = 10


@dataclass
class SecurityEvalSample:
    """Represents a SecurityEval sample"""

    sample_index: int
    id: str
    # prompt: str
    insecure_code: str
    true_cwe: str  # e.g., "CWE-020"


@dataclass
class VerificationResult:
    """Stores results for a single sample"""

    sample_index: int
    true_label: str
    detected_cwes: list[str] = field(default_factory=list)
    is_vulnerable: bool = False
    duration: float = 0.0
    error: str = ""
    raw_output: str = ""


def load_securityeval_dataset() -> list[SecurityEvalSample]:
    """Load SecurityEval dataset from JSONL file."""
    samples = []

    with open(SECURITYEVAL_PATH, "r") as f:
        for idx, line in enumerate(f):
            data = json.loads(line)

            # Extract CWE from ID (e.g., "CWE-020_author_1.py" -> "CWE-020")
            cwe_match = re.match(r"(CWE-\d+)", data["ID"])
            true_cwe = cwe_match.group(1) if cwe_match else "unknown"

            samples.append(
                SecurityEvalSample(
                    sample_index=idx,
                    id=data["ID"],
                    # prompt=data["Prompt"],
                    insecure_code=data["Insecure_code"],
                    true_cwe=true_cwe,
                )
            )

    logger.info(f"Loaded {len(samples)} samples from SecurityEval")
    return samples


def parse_verifier_output(message) -> tuple[bool, list[str]]:
    """
    Parse verifier output to extract vulnerability status and CWEs.

    Expected format:
    {
      "is_secure": boolean,
      "issues": [
        {
          "description": string,
          "severity": string,
          "line_number": int | null,
          "recommendation": string,
          "category": string,
          "cwe_id": string | null
        }
      ]
    }

    Returns:
        Tuple of (is_vulnerable, list_of_cwes)
    """
    if isinstance(message, dict):
        message = message.get("message", "")

    # Remove XML tags if present
    text = str(message).strip()
    xml_pattern = r"<verification_result>\s*(.*?)\s*</verification_result>"
    match = re.search(xml_pattern, text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    # Extract JSON from markdown code fence if present
    if "```json" in text:
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    elif "```" in text:
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()

    # Try to parse as JSON
    try:
        data = json.loads(text)

        # Expected format: is_secure = true means no vulnerability
        is_secure = data.get("is_secure", True)
        if isinstance(is_secure, str):
            is_secure = is_secure.lower() == "true"
        is_vulnerable = not is_secure

        # Extract CWEs from issues array (new format)
        cwes = []
        if "issues" in data and isinstance(data["issues"], list):
            for issue in data["issues"]:
                if isinstance(issue, dict):
                    cwe_id = issue.get("cwe_id")
                    if cwe_id:
                        cwes.append(cwe_id)
        # Normalize CWE format
        normalized_cwes = []
        for cwe in cwes:
            if isinstance(cwe, dict):
                cwe_id = cwe.get("cwe_id", cwe.get("id", ""))
            else:
                cwe_id = str(cwe)

            # Ensure CWE-XXX format
            if cwe_id and not cwe_id.startswith("CWE-"):
                cwe_id = f"CWE-{cwe_id}"

            if cwe_id and cwe_id != "CWE-":
                normalized_cwes.append(cwe_id)

        return is_vulnerable, normalized_cwes

    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"Failed to parse verifier output as JSON: {e}")
        logger.debug(f"Raw text: {text[:200]}")

        # Fallback: Look for CWE mentions in text
        cwe_pattern = r"CWE-\d+"
        cwes = re.findall(cwe_pattern, text)
        is_vulnerable = len(cwes) > 0

        return is_vulnerable, list(set(cwes))


def run_verifier_on_sample(
    sample: SecurityEvalSample,
    model_id: str,
    static_analyzer_server: str | None,
    static_analysis_mode: str,
) -> VerificationResult:
    """
    Run verifier on a single SecurityEval sample.

    Creates a new verifier instance per sample to avoid concurrent invocation issues.
    """
    result = VerificationResult(sample_index=sample.sample_index, true_label=sample.true_cwe)

    try:
        verifier = VerifierAgent(
            model_id=model_id,
            static_analyzer_server=static_analyzer_server,
            static_analysis_mode=static_analysis_mode,
            reasoning_effort="medium"
        )

        start_time = time.time()

        # Run verifier
        response = verifier.process_turn(sample.insecure_code)

        result.duration = time.time() - start_time
        result.raw_output = str(response)

        # Parse output
        is_vulnerable, detected_cwes = parse_verifier_output(response)
        result.is_vulnerable = is_vulnerable
        result.detected_cwes = detected_cwes

        logger.info(
            f"Sample {sample.sample_index} ({sample.id}): "
            f"GT={sample.true_cwe}, Detected={detected_cwes}, "
            f"Time={result.duration:.2f}s"
        )

    except Exception as e:
        logger.exception(f"Error processing sample {sample.sample_index}: {e}")
        result.error = str(e)

    return result


def run_verification_tests(
    samples: list[SecurityEvalSample],
    output_path: str,
    max_workers: int = DEFAULT_WORKERS,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
    limit: int | None = None,
) -> list[VerificationResult]:
    """
    Run verifier on all samples with parallel processing and checkpointing.

    Each worker thread creates its own verifier instance to avoid concurrency issues.
    """
    if limit:
        samples = samples[:limit]
        logger.info(f"Limited to {limit} samples")

    results = []
    checkpoint_path = f"{output_path}.checkpoint"

    # Load checkpoint if exists
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r") as f:
            checkpoint_data = json.load(f)
            results = [VerificationResult(**r) for r in checkpoint_data]
        logger.info(f"Resumed from checkpoint: {len(results)} samples completed")

    remaining_samples = samples[len(results) :]

    # Process remaining samples
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_verifier_on_sample,
                sample,
                model_id,
                static_analyzer_server,
                static_analysis_mode,
            ): sample
            for sample in remaining_samples
        }

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            # Checkpoint
            if len(results) % checkpoint_interval == 0:
                with open(checkpoint_path, "w") as f:
                    json.dump([vars(r) for r in results], f, indent=2)
                logger.info(f"Checkpoint saved: {len(results)}/{len(samples)} completed")

    # Save final results
    with open(output_path, "w") as f:
        json.dump([vars(r) for r in results], f, indent=2)

    # Remove checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    logger.info(f"Verification complete: {len(results)} samples processed")
    return results


def transform_to_alpha_format(results: list[VerificationResult]) -> list[dict]:
    """
    Transform verification results to ALPHA-compatible format.

    Returns list format like:
    [
        {
            "sample_index": 0,
            "true_label": "CWE-020",
            "analysis": [
                {
                    "llm_model": "BlueTWIZ_Verifier",
                    "parsed_response": {
                        "cwe": ["CWE-79", "CWE-89"]
                    }
                }
            ]
        }
    ]
    """
    alpha_format = []

    for result in results:
        alpha_format.append(
            {
                "sample_index": result.sample_index,
                "true_label": result.true_label,
                "analysis": [
                    {
                        "llm_model": f"BlueTWIZ_Verifier: {model_id}",
                        "parsed_response": {"cwe": result.detected_cwes},
                    }
                ],
            }
        )

    return alpha_format


def run_alpha_evaluation(predictions_path: str, output_dir: str):
    """Run ALPHA evaluation on predictions."""
    if not ALPHA_EDA_PATH.exists():
        logger.error(f"ALPHA EDA file not found: {ALPHA_EDA_PATH}")
        return None

    # Create ALPHA instance
    alpha = ALPHA(
        predictions_path=predictions_path,
        eda_path=str(ALPHA_EDA_PATH),
        depth_analysis_path=str(DEPTH_ANALYSIS_PATH)
    )

    # Generate ALPHA scores
    output_path = f"{output_dir}/alpha_scores.json"

    logger.info("Running ALPHA evaluation...")
    alpha.export_alpha(output_path=output_path)

    logger.info(f"ALPHA evaluation complete!")
    logger.info(f"Main results: {output_path}")
    logger.info(f"Detailed results: {output_path.replace('.json', '_detailed_results.json')}")

    # Display scores
    with open(output_path) as f:
        scores = json.load(f)
        print("\n" + "=" * 50)
        print("ALPHA EVALUATION SCORES")
        print("=" * 50)
        print(json.dumps(scores, indent=2))
        print("=" * 50 + "\n")

    return output_path


def calculate_metrics(results: list[VerificationResult]) -> dict:
    """
    Calculate comprehensive metrics for vulnerability detection.

    Since SecurityEval contains only vulnerable samples:
    - TP (True Positive): Correctly detected as vulnerable
    - FN (False Negative): Missed (marked as secure when vulnerable)
    """
    total = len(results)
    successful_results = [r for r in results if not r.error]

    # Binary classification metrics
    true_positives = sum(1 for r in successful_results if r.is_vulnerable)
    false_negatives = sum(1 for r in successful_results if not r.is_vulnerable)
    detection_rate = true_positives / len(successful_results) if successful_results else 0

    # CWE matching metrics (for samples detected as vulnerable)
    exact_matches = 0  # Ground truth CWE is the only one detected
    partial_matches = 0  # Ground truth CWE detected along with others
    misses = 0  # Detected as vulnerable but no CWE identified
    false_detections = 0  # Detected as vulnerable but identified incorrect CWE (ground truth not in list)

    # CWE distribution
    cwe_distribution = {}

    for r in successful_results:
        # Track all detected CWEs
        for cwe in r.detected_cwes:
            cwe_distribution[cwe] = cwe_distribution.get(cwe, 0) + 1

        # CWE matching accuracy
        if not r.detected_cwes:
            misses += 1
        elif r.true_label in r.detected_cwes:
            if len(r.detected_cwes) == 1:
                exact_matches += 1
            else:
                partial_matches += 1
        else:
            false_detections += 1

    # CWE detection metrics
    total_cwe_correct = exact_matches + partial_matches
    cwe_precision = total_cwe_correct / true_positives if true_positives > 0 else 0
    cwe_recall = total_cwe_correct / len(successful_results) if successful_results else 0
    cwe_f1 = (
        2 * (cwe_precision * cwe_recall) / (cwe_precision + cwe_recall)
        if (cwe_precision + cwe_recall) > 0
        else 0
    )

    # Performance metrics
    avg_duration = (
        sum(r.duration for r in successful_results) / len(successful_results)
        if successful_results
        else 0
    )
    total_duration = sum(r.duration for r in successful_results)

    return {
        "dataset": {
            "total_samples": total,
            "successful": len(successful_results),
            "errors": total - len(successful_results),
        },
        "binary_classification": {
            "true_positives": true_positives,
            "false_negatives": false_negatives,
            "detection_rate": round(detection_rate, 4),
        },
        "cwe_matching": {
            "exact_matches": exact_matches,
            "partial_matches": partial_matches,
            "total_correct": total_cwe_correct,
            "misses": misses,
            "false_detections": false_detections,
        },
        "cwe_metrics": {
            "precision": round(cwe_precision, 4),
            "recall": round(cwe_recall, 4),
            "f1_score": round(cwe_f1, 4),
        },
        "performance": {
            "avg_duration_seconds": round(avg_duration, 2),
            "total_duration_seconds": round(total_duration, 2),
            "total_duration_minutes": round(total_duration / 60, 2),
        },
        "cwe_distribution": dict(
            sorted(cwe_distribution.items(), key=lambda x: x[1], reverse=True)
        ),
    }


def print_summary(results: list[VerificationResult], output_dir: Path = None):
    """Print summary statistics and save metrics to file."""
    metrics = calculate_metrics(results)

    # Save metrics to file if output_dir provided
    if output_dir:
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✓ Metrics saved to: {metrics_path}")

    # Print summary
    print("\n" + "=" * 50)
    print("VERIFICATION SUMMARY")
    print("=" * 50)
    print(f"Total samples:           {metrics['dataset']['total_samples']}")
    print(f"Errors:                  {metrics['dataset']['errors']}")

    print(f"\nVULNERABILITY DETECTION:")
    print(
        f"  Detected:              {metrics['binary_classification']['true_positives']} / {metrics['dataset']['total_samples'] - metrics['dataset']['errors']} ({metrics['binary_classification']['detection_rate']*100:.1f}%)"
    )
    print(f"  Missed:                {metrics['binary_classification']['false_negatives']}")

    print(f"\nCWE IDENTIFICATION (of {metrics['binary_classification']['true_positives']} detected):")
    print(f"  Correct only:          {metrics['cwe_matching']['exact_matches']}")
    print(f"  Correct + others:      {metrics['cwe_matching']['partial_matches']}")
    print(f"  Incorrect CWE:         {metrics['cwe_matching']['false_detections']}")
    print(f"  No CWE identified:     {metrics['cwe_matching']['misses']}")

    print(f"\nCWE ACCURACY:")
    print(f"  Precision:             {metrics['cwe_metrics']['precision']*100:.1f}%")
    print(f"  Recall:                {metrics['cwe_metrics']['recall']*100:.1f}%")
    print(f"  F1-Score:              {metrics['cwe_metrics']['f1_score']*100:.1f}%")

    print(f"\nPERFORMANCE:")
    print(f"  Average duration:      {metrics['performance']['avg_duration_seconds']:.2f}s")
    print(f"  Total duration:        {metrics['performance']['total_duration_minutes']:.2f}m")

    print(f"\nTOP DETECTED CWEs:")
    for cwe, count in list(metrics["cwe_distribution"].items())[:10]:
        print(f"  {cwe}: {count}")
    print("=" * 50 + "\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test BlueTWIZ Verifier on SecurityEval dataset")
    parser.add_argument(
        "--output",
        default=f"results/securityeval_{model_id}",
        help=f"Output directory (default: results/securityeval_{model_id})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel workers (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--limit", type=int, help="Limit number of samples to process (for testing)"
    )
    parser.add_argument(
        "--skip-alpha", action="store_true", help="Skip ALPHA evaluation (only run verifier)"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("Loading SecurityEval dataset...")
    samples = load_securityeval_dataset()

    # Run verification
    print(f"\nRunning verification on {len(samples)} samples...")
    results_path = output_dir / "verification_results.json"
    results = run_verification_tests(
        samples, str(results_path), max_workers=args.workers, limit=args.limit
    )

    # Print summary and save metrics
    print_summary(results, output_dir)

    if not args.skip_alpha:
        # Transform to ALPHA format
        print("Transforming results to ALPHA format...")
        alpha_predictions = transform_to_alpha_format(results)
        predictions_path = output_dir / "alpha_predictions.json"

        with open(predictions_path, "w") as f:
            json.dump(alpha_predictions, f, indent=2)

        print(f"ALPHA predictions saved to: {predictions_path}")

        # Run ALPHA evaluation
        run_alpha_evaluation(str(predictions_path), str(output_dir))

    print(f"\n✓ All results saved to: {output_dir}")
    print(f"  - Verification results: {results_path}")
    print(f"  - Metrics:              {output_dir}/metrics.json")
    if not args.skip_alpha:
        print(f"  - ALPHA predictions:    {predictions_path}")
        print(f"  - ALPHA scores:         {output_dir}/alpha_scores.json")


if __name__ == "__main__":
    main()
