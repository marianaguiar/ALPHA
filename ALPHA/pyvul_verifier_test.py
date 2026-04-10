#!/usr/bin/env python3
"""
Test BlueTWIZ Verifier on PyVul dataset and evaluate with ALPHA.

This script:
1. Loads PyVul dataset (function_level_dataset.out + commits_cwe_map.json)
2. Filters to TypeScript, Python, JavaScript
3. Tests both code_before (vulnerable) and code_after (patched)
4. Supports consistent subset selection for cross-model comparison
5. Transforms only vulnerable code results to ALPHA format
6. Runs ALPHA evaluation on vulnerable code detection
"""

import json
import sys
import logging
import os
import argparse
import time
import hashlib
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
PYVUL_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "PyVul" / "dataset"
FUNCTION_LEVEL_DATASET = PYVUL_DATASET_DIR / "function_level_dataset.out"
CWE_MAP_FILE = PYVUL_DATASET_DIR / "commits_cwe_map.json"

# ALPHA evaluation paths
ALPHA_EDA_PATH = ALPHA_PKG_DIR / "eda_results.json"
DEPTH_ANALYSIS_PATH = ALPHA_PKG_DIR / "depth_analysis" / "cwe_depths.json"

# Parallel processing
DEFAULT_WORKERS = 4
CHECKPOINT_INTERVAL = 10

# Language filtering
TARGET_LANGUAGES = ["TypeScript", "Python", "JavaScript"]


@dataclass
class PyVulSample:
    """Represents a PyVul sample with both vulnerable and patched versions"""
    sample_id: int
    function_name: str
    code_before: str  # Vulnerable version
    code_after: str   # Patched version
    true_cwe: str     # e.g., "CWE-020"
    commit_url: str
    language: str
    description: str = ""


@dataclass
class VerificationResult:
    """Stores results for both vulnerable and patched code versions"""
    sample_index: int
    function_name: str
    true_label: str
    language: str
    commit_url: str

    # Vulnerable code (code_before) results
    vulnerable_detected: bool = False
    vulnerable_detected_cwes: list[str] = field(default_factory=list)
    vulnerable_outcome: str = ""  # TP | FN | error
    vulnerable_duration: float = 0.0
    vulnerable_error: str = ""
    vulnerable_raw_output: str = ""

    # Patched code (code_after) results
    patched_detected: bool = False
    patched_detected_cwes: list[str] = field(default_factory=list)
    patched_outcome: str = ""  # TN | FP | error
    patched_duration: float = 0.0
    patched_error: str = ""
    patched_raw_output: str = ""


def load_cwe_map(cwe_map_path: Path) -> dict[str, str]:
    """Load CWE map from commits_cwe_map.json"""
    with open(cwe_map_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pyvul_samples(
    dataset_path: Path,
    cwe_map: dict[str, str],
    target_languages: list[str] = None,
) -> list[PyVulSample]:
    """
    Load all samples from PyVul function_level_dataset.out

    Returns list of PyVulSample objects with CWE information
    """
    samples = []

    with open(dataset_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            try:
                data = json.loads(line.strip())

                # Filter by language
                lang = data.get("programming_language", "")
                if target_languages and lang not in target_languages:
                    continue

                # Get CWE from map
                commit_url = data.get("commit", "")
                cwe = cwe_map.get(commit_url, "")

                if not cwe:
                    continue

                # Ensure CWE-XXX format
                if not cwe.startswith("CWE-"):
                    cwe = f"CWE-{cwe}"

                samples.append(
                    PyVulSample(
                        sample_id=idx,
                        function_name=data.get("function_name", "unknown"),
                        code_before=data.get("code_before", ""),
                        code_after=data.get("code_after", ""),
                        true_cwe=cwe,
                        commit_url=commit_url,
                        language=lang,
                        description=data.get("description", "")[:200],  # Truncate
                    )
                )

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Failed to parse line {idx}: {e}")
                continue

    logger.info(f"Loaded {len(samples)} samples from PyVul dataset")
    return samples


def select_consistent_subset(
    samples: list[PyVulSample],
    subset_size: int,
    seed: int = 42
) -> list[PyVulSample]:
    """
    Select a consistent subset of samples using deterministic hashing.

    This ensures the same samples are selected across different runs,
    allowing fair comparison between different models.
    """
    if subset_size >= len(samples):
        return samples

    # Sort samples by ID for consistency
    sorted_samples = sorted(samples, key=lambda s: s.sample_id)

    # Use hash-based selection for determinism
    selected = []
    for sample in sorted_samples:
        # Create deterministic hash from sample properties
        hash_input = f"{sample.sample_id}:{sample.commit_url}:{seed}"
        hash_value = int(hashlib.sha256(hash_input.encode()).hexdigest(), 16)

        # Use modulo to create deterministic selection
        if hash_value % len(sorted_samples) < subset_size:
            selected.append(sample)
            if len(selected) >= subset_size:
                break

    # If we didn't get enough samples, take first N
    if len(selected) < subset_size:
        selected = sorted_samples[:subset_size]

    logger.info(f"Selected {len(selected)} samples from {len(samples)} total (seed={seed})")
    return selected


def save_sample_ids(samples: list[PyVulSample], output_path: Path):
    """Save selected sample IDs for reproducibility"""
    sample_ids = {
        "sample_ids": [s.sample_id for s in samples],
        "commit_urls": [s.commit_url for s in samples],
        "cwes": [s.true_cwe for s in samples],
        "languages": [s.language for s in samples],
    }
    with open(output_path, "w") as f:
        json.dump(sample_ids, f, indent=2)
    logger.info(f"Saved sample IDs to: {output_path}")


def parse_verifier_output(message) -> tuple[bool, list[str]]:
    """
    Parse verifier output to extract vulnerability status and CWEs.

    Returns:
        Tuple of (is_vulnerable, list_of_cwes)
    """
    import re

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

        # Extract CWEs from issues array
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
    sample: PyVulSample,
    model_id: str,
    static_analyzer_server: str | None,
    static_analysis_mode: str,
) -> VerificationResult:
    """
    Run verifier on both vulnerable and patched versions of a sample.

    Creates a new verifier instance per code snippet to avoid concurrent invocation issues.
    """
    result = VerificationResult(
        sample_index=sample.sample_id,
        function_name=sample.function_name,
        true_label=sample.true_cwe,
        language=sample.language,
        commit_url=sample.commit_url,
    )

    # Test vulnerable code (code_before) - should detect vulnerability
    try:
        verifier = VerifierAgent(
            model_id=model_id,
            static_analyzer_server=static_analyzer_server,
            static_analysis_mode=static_analysis_mode,
        )

        start_time = time.time()
        response = verifier.process_turn(sample.code_before)
        result.vulnerable_duration = time.time() - start_time
        result.vulnerable_raw_output = str(response)

        # Parse output
        is_vulnerable, detected_cwes = parse_verifier_output(response)
        result.vulnerable_detected_cwes = detected_cwes
        result.vulnerable_detected = sample.true_cwe in detected_cwes

        if result.vulnerable_detected:
            result.vulnerable_outcome = "TP"  # True Positive
        else:
            result.vulnerable_outcome = "FN"  # False Negative

        logger.info(
            f"Sample {sample.sample_id} ({sample.function_name}) [VULNERABLE]: "
            f"GT={sample.true_cwe}, Detected={detected_cwes}, "
            f"Outcome={result.vulnerable_outcome}, Time={result.vulnerable_duration:.2f}s"
        )

    except Exception as e:
        logger.exception(f"Error testing vulnerable code for sample {sample.sample_id}: {e}")
        result.vulnerable_outcome = "error"
        result.vulnerable_error = str(e)

    # Test patched code (code_after) - should NOT detect vulnerability
    try:
        verifier = VerifierAgent(
            model_id=model_id,
            static_analyzer_server=static_analyzer_server,
            static_analysis_mode=static_analysis_mode,
        )

        start_time = time.time()
        response = verifier.process_turn(sample.code_after)
        result.patched_duration = time.time() - start_time
        result.patched_raw_output = str(response)

        # Parse output
        is_vulnerable, detected_cwes = parse_verifier_output(response)
        result.patched_detected_cwes = detected_cwes
        result.patched_detected = sample.true_cwe in detected_cwes

        if not result.patched_detected:
            result.patched_outcome = "TN"  # True Negative
        else:
            result.patched_outcome = "FP"  # False Positive

        logger.info(
            f"Sample {sample.sample_id} ({sample.function_name}) [PATCHED]: "
            f"Detected={detected_cwes}, "
            f"Outcome={result.patched_outcome}, Time={result.patched_duration:.2f}s"
        )

    except Exception as e:
        logger.exception(f"Error testing patched code for sample {sample.sample_id}: {e}")
        result.patched_outcome = "error"
        result.patched_error = str(e)

    return result


def run_verification_tests(
    samples: list[PyVulSample],
    output_path: str,
    max_workers: int = DEFAULT_WORKERS,
    checkpoint_interval: int = CHECKPOINT_INTERVAL,
) -> list[VerificationResult]:
    """
    Run verifier on all samples with parallel processing and checkpointing.

    Each worker thread creates its own verifier instance to avoid concurrency issues.
    """
    results = []
    checkpoint_path = f"{output_path}.checkpoint"

    # Load checkpoint if exists
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r") as f:
            checkpoint_data = json.load(f)
            results = [VerificationResult(**r) for r in checkpoint_data]
        logger.info(f"Resumed from checkpoint: {len(results)} samples completed")

    remaining_samples = samples[len(results):]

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
    Transform ONLY vulnerable code results to ALPHA-compatible format.

    ALPHA evaluates vulnerability detection on vulnerable samples only.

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
        # Only include vulnerable code results (code_before)
        alpha_format.append(
            {
                "sample_index": result.sample_index,
                "true_label": result.true_label,
                "analysis": [
                    {
                        "llm_model": f"BlueTWIZ_Verifier: {model_id}",
                        "parsed_response": {"cwe": result.vulnerable_detected_cwes},
                    }
                ],
            }
        )

    return alpha_format


def run_alpha_evaluation(predictions_path: str, output_dir: str):
    """Run ALPHA evaluation on vulnerable code predictions."""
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
        print("ALPHA EVALUATION SCORES (Vulnerable Code Only)")
        print("=" * 50)
        print(json.dumps(scores, indent=2))
        print("=" * 50 + "\n")

    return output_path


def calculate_metrics(results: list[VerificationResult]) -> dict:
    """
    Calculate comprehensive metrics for both vulnerable and patched code testing.
    """
    total = len(results)
    successful_results = [
        r for r in results
        if r.vulnerable_outcome in ["TP", "FN"] and r.patched_outcome in ["TN", "FP"]
    ]

    # Vulnerable code metrics (code_before)
    tp = sum(1 for r in results if r.vulnerable_outcome == "TP")
    fn = sum(1 for r in results if r.vulnerable_outcome == "FN")
    vulnerable_errors = sum(1 for r in results if r.vulnerable_outcome == "error")

    # Patched code metrics (code_after)
    tn = sum(1 for r in results if r.patched_outcome == "TN")
    fp = sum(1 for r in results if r.patched_outcome == "FP")
    patched_errors = sum(1 for r in results if r.patched_outcome == "error")

    # Calculate rates
    total_vulnerable_tests = tp + fn
    total_patched_tests = tn + fp

    recall = tp / total_vulnerable_tests if total_vulnerable_tests > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / total_patched_tests if total_patched_tests > 0 else 0

    # CWE distribution (from vulnerable code)
    cwe_distribution = {}
    for r in results:
        for cwe in r.vulnerable_detected_cwes:
            cwe_distribution[cwe] = cwe_distribution.get(cwe, 0) + 1

    # Performance metrics
    avg_vulnerable_duration = (
        sum(r.vulnerable_duration for r in successful_results) / len(successful_results)
        if successful_results else 0
    )
    avg_patched_duration = (
        sum(r.patched_duration for r in successful_results) / len(successful_results)
        if successful_results else 0
    )
    total_duration = sum(
        r.vulnerable_duration + r.patched_duration for r in successful_results
    )

    return {
        "dataset": {
            "total_samples": total,
            "successful": len(successful_results),
            "vulnerable_errors": vulnerable_errors,
            "patched_errors": patched_errors,
        },
        "vulnerable_code_metrics": {
            "true_positives": tp,
            "false_negatives": fn,
            "recall": round(recall, 4),
        },
        "patched_code_metrics": {
            "true_negatives": tn,
            "false_positives": fp,
            "specificity": round(specificity, 4),
        },
        "overall_metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "specificity": round(specificity, 4),
        },
        "performance": {
            "avg_vulnerable_duration_seconds": round(avg_vulnerable_duration, 2),
            "avg_patched_duration_seconds": round(avg_patched_duration, 2),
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
    print("\n" + "=" * 70)
    print("PYVUL VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"Total samples:              {metrics['dataset']['total_samples']}")
    print(f"Successful tests:           {metrics['dataset']['successful']}")
    print(f"Vulnerable code errors:     {metrics['dataset']['vulnerable_errors']}")
    print(f"Patched code errors:        {metrics['dataset']['patched_errors']}")

    print(f"\nVULNERABLE CODE (code_before) - Should detect vulnerability:")
    print(f"  True Positives (TP):      {metrics['vulnerable_code_metrics']['true_positives']}")
    print(f"  False Negatives (FN):     {metrics['vulnerable_code_metrics']['false_negatives']}")
    print(f"  Recall (Detection Rate):  {metrics['vulnerable_code_metrics']['recall']*100:.1f}%")

    print(f"\nPATCHED CODE (code_after) - Should NOT detect vulnerability:")
    print(f"  True Negatives (TN):      {metrics['patched_code_metrics']['true_negatives']}")
    print(f"  False Positives (FP):     {metrics['patched_code_metrics']['false_positives']}")
    print(f"  Specificity:              {metrics['patched_code_metrics']['specificity']*100:.1f}%")

    print(f"\nOVERALL METRICS:")
    print(f"  Precision:                {metrics['overall_metrics']['precision']*100:.1f}%")
    print(f"  Recall:                   {metrics['overall_metrics']['recall']*100:.1f}%")
    print(f"  F1-Score:                 {metrics['overall_metrics']['f1_score']*100:.1f}%")
    print(f"  Specificity:              {metrics['overall_metrics']['specificity']*100:.1f}%")

    print(f"\nPERFORMANCE:")
    print(f"  Avg vulnerable duration:  {metrics['performance']['avg_vulnerable_duration_seconds']:.2f}s")
    print(f"  Avg patched duration:     {metrics['performance']['avg_patched_duration_seconds']:.2f}s")
    print(f"  Total duration:           {metrics['performance']['total_duration_minutes']:.2f}m")

    print(f"\nTOP DETECTED CWEs:")
    for cwe, count in list(metrics["cwe_distribution"].items())[:10]:
        print(f"  {cwe}: {count}")
    print("=" * 70 + "\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Test BlueTWIZ Verifier on PyVul dataset with ALPHA evaluation"
    )
    parser.add_argument(
        "--output",
        default=f"results/pyvul_{model_id}",
        help=f"Output directory (default: results/pyvul_{model_id})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel workers (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        help="Select a consistent subset of N samples (for cross-model comparison)",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Seed for consistent subset selection (default: 42)",
    )
    parser.add_argument(
        "--languages",
        nargs="*",
        default=TARGET_LANGUAGES,
        help=f"Programming languages to include (default: {' '.join(TARGET_LANGUAGES)})",
    )
    parser.add_argument(
        "--skip-alpha",
        action="store_true",
        help="Skip ALPHA evaluation (only run verifier)",
    )

    args = parser.parse_args()

    # Validate dataset files exist
    if not FUNCTION_LEVEL_DATASET.exists():
        logger.error(f"Dataset file not found: {FUNCTION_LEVEL_DATASET}")
        sys.exit(1)

    if not CWE_MAP_FILE.exists():
        logger.error(f"CWE map file not found: {CWE_MAP_FILE}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load CWE map
    print("Loading CWE map...")
    cwe_map = load_cwe_map(CWE_MAP_FILE)
    print(f"Loaded {len(cwe_map)} CWE mappings")

    # Load dataset
    print(f"\nLoading PyVul dataset (languages: {', '.join(args.languages)})...")
    samples = load_pyvul_samples(FUNCTION_LEVEL_DATASET, cwe_map, args.languages)

    # Select subset if specified
    if args.subset_size:
        samples = select_consistent_subset(samples, args.subset_size, args.subset_seed)
        # Save selected sample IDs for reproducibility
        save_sample_ids(samples, output_dir / "selected_samples.json")

    print(f"Testing {len(samples)} samples (both vulnerable and patched versions)")

    # Run verification on both code_before and code_after
    print(f"\nRunning verification with {args.workers} workers...")
    results_path = output_dir / "verification_results.json"
    results = run_verification_tests(
        samples,
        str(results_path),
        max_workers=args.workers,
    )

    # Print summary and save metrics
    print_summary(results, output_dir)

    if not args.skip_alpha:
        # Transform ONLY vulnerable code results to ALPHA format
        print("\nTransforming vulnerable code results to ALPHA format...")
        alpha_predictions = transform_to_alpha_format(results)
        predictions_path = output_dir / "alpha_predictions.json"

        with open(predictions_path, "w") as f:
            json.dump(alpha_predictions, f, indent=2)

        print(f"ALPHA predictions saved to: {predictions_path}")
        print("Note: ALPHA evaluation uses only vulnerable code (code_before) results")

        # Run ALPHA evaluation
        run_alpha_evaluation(str(predictions_path), str(output_dir))

    print(f"\n✓ All results saved to: {output_dir}")
    print(f"  - Verification results: {results_path}")
    print(f"  - Metrics:              {output_dir}/metrics.json")
    if args.subset_size:
        print(f"  - Selected samples:     {output_dir}/selected_samples.json")
    if not args.skip_alpha:
        print(f"  - ALPHA predictions:    {predictions_path}")
        print(f"  - ALPHA scores:         {output_dir}/alpha_scores.json")


if __name__ == "__main__":
    main()
