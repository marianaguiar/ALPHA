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

from functools import lru_cache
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

from src.verifier.verifier_sats import VerifierAgent
from src.verifier.repo_manager import RepoManager
from src.logging_utils import configure_logging
from ALPHA import ALPHA

configure_logging(logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("strands.models.bedrock").setLevel(logging.INFO)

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
REASONING_EFFORT = "high"

# Initialize repo manager globally (reuse across samples)
repo_manager = RepoManager()


@dataclass
class PyVulSample:
    """Represents a PyVul sample with both vulnerable and patched versions"""

    sample_id: int
    function_name: str
    code_before: str  # Vulnerable version
    code_after: str  # Patched version
    true_cwe: str  # e.g., "CWE-020"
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


@lru_cache(maxsize=1)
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
    samples: list[PyVulSample], subset_size: int, seed: int = 42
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
    For vulnerable code: searches using code_before at parent commit.
    For patched code: searches using code_after at fix commit.
    """
    result = VerificationResult(
        sample_index=sample.sample_id,
        function_name=sample.function_name,
        true_label=sample.true_cwe,
        language=sample.language,
        commit_url=sample.commit_url,
    )

    # Try to find the actual file in the repository
    # NOTE: The commit URL points to the FIX commit (patched state)
    # We use code_after to find the file path, then checkout parent commit for vulnerable version
    vulnerable_file_path = None
    patched_file_path = None

    logger.debug(f"\n{'~'*80}")
    logger.debug(f"CHECKING FILE SEARCH CONDITIONS FOR SAMPLE {sample.sample_id}")
    logger.debug(f"  sample.commit_url: {sample.commit_url if sample.commit_url else 'NONE/EMPTY'}")
    logger.debug(
        f"  sample.code_after length: {len(sample.code_after) if sample.code_after else 0}"
    )
    logger.debug(
        f"  sample.code_before length: {len(sample.code_before) if sample.code_before else 0}"
    )
    logger.debug(
        f"  static_analyzer_server: {static_analyzer_server if static_analyzer_server else 'NONE/EMPTY'}"
    )
    logger.debug(f"{'~'*80}\n")

    # Try to find files if we have commit URL and static analyzer enabled
    if sample.commit_url and static_analyzer_server:
        try:
            logger.debug(f"\n{'='*80}")
            logger.debug(f"SAMPLE {sample.sample_id}: Attempting to find file in repo")
            logger.debug(f"{'='*80}")
            logger.debug(f"  Commit URL: {sample.commit_url}")
            logger.debug(f"  Function: {sample.function_name}")
            logger.debug(f"  Language: {sample.language}")

            # Find vulnerable file if we have code_before
            if sample.code_before:
                logger.debug(f"Step 1: Looking for vulnerable file (parent commit)...")
                logger.debug(f"  code_before length: {len(sample.code_before)} chars")
                vulnerable_file_path = repo_manager.prepare_file_for_analysis(
                    commit_url=sample.commit_url,
                    function_name=sample.function_name,
                    code_snippet=sample.code_before,
                    language=sample.language,
                    use_parent_commit=True,
                )
            else:
                logger.debug(f"Step 1: Skipping vulnerable file (code_before is empty)")

            # Find patched file if we have code_after
            if sample.code_after:
                logger.debug(f"Step 2: Looking for patched file (fix commit)...")
                logger.debug(f"  code_after length: {len(sample.code_after)} chars")
                patched_file_path = repo_manager.prepare_file_for_analysis(
                    commit_url=sample.commit_url,
                    function_name=sample.function_name,
                    code_snippet=sample.code_after,
                    language=sample.language,
                    use_parent_commit=False,
                )
            else:
                logger.debug(f"Step 2: Skipping patched file (code_after is empty)")

            logger.debug(f"\n{'='*80}")
            if vulnerable_file_path:
                logger.debug(f"✓ VULNERABLE FILE FOUND: {vulnerable_file_path}")
            else:
                logger.debug(f"✗ VULNERABLE FILE NOT FOUND")

            if patched_file_path:
                logger.debug(f"✓ PATCHED FILE FOUND: {patched_file_path}")
            else:
                logger.debug(f"✗ PATCHED FILE NOT FOUND")
            logger.debug(f"{'='*80}\n")

        except Exception as e:
            logger.error(
                f"Exception while preparing files for sample {sample.sample_id}: {e}", exc_info=True
            )
            vulnerable_file_path = None
            patched_file_path = None

    # Test vulnerable code (code_before) - should detect vulnerability
    # Skip if code_before doesn't exist
    if not sample.code_before:
        logger.debug(f"Skipping vulnerable code test (code_before is empty)")
        result.vulnerable_outcome = "skipped"
    else:
        try:
            # Only enable static analysis if we have the actual file
            use_static_analysis = static_analyzer_server if vulnerable_file_path else None

            verifier = VerifierAgent(
                model_id=model_id,
                static_analyzer_server=use_static_analysis,
                static_analysis_mode=static_analysis_mode,
                reasoning_effort=REASONING_EFFORT,
            )

            if not vulnerable_file_path and static_analyzer_server:
                logger.warning(
                    f"Sample {sample.sample_id}: File not found, static analysis disabled for vulnerable code"
                )

            start_time = time.time()
            response = verifier.process_turn(
                sample.code_before,
                input_path=str(vulnerable_file_path) if vulnerable_file_path else None,
                language=sample.language,
            )
            result.vulnerable_duration = time.time() - start_time
            result.vulnerable_raw_output = str(response)

            # Parse output - get both vulnerability status and detected CWEs
            is_vulnerable, detected_cwes = parse_verifier_output(response)
            result.vulnerable_detected_cwes = detected_cwes
            result.vulnerable_detected = sample.true_cwe in detected_cwes

            # Binary classification based on detecting ANY vulnerability (not necessarily correct CWE)
            if is_vulnerable:
                result.vulnerable_outcome = "TP"  # True Positive - detected vulnerability
            else:
                result.vulnerable_outcome = "FN"  # False Negative - missed vulnerability

            logger.info(
                f"Sample {sample.sample_id} ({sample.function_name}) [VULNERABLE]: "
                f"GT={sample.true_cwe}, Detected={detected_cwes}, IsVuln={is_vulnerable}, "
                f"Outcome={result.vulnerable_outcome}, Time={result.vulnerable_duration:.2f}s"
            )

        except Exception as e:
            logger.exception(f"Error testing vulnerable code for sample {sample.sample_id}: {e}")
            result.vulnerable_outcome = "error"
            result.vulnerable_error = str(e)

    # Test patched code (code_after) - should NOT detect vulnerability
    # Skip if code_after doesn't exist
    if not sample.code_after:
        logger.debug(f"Skipping patched code test (code_after is empty)")
        result.patched_outcome = "skipped"
    else:
        try:
            # Only enable static analysis if we have the actual file
            use_static_analysis = static_analyzer_server if patched_file_path else None

            verifier = VerifierAgent(
                model_id=model_id,
                static_analyzer_server=use_static_analysis,
                static_analysis_mode=static_analysis_mode,
                reasoning_effort=REASONING_EFFORT,
            )

            if not patched_file_path and static_analyzer_server:
                logger.warning(
                    f"Sample {sample.sample_id}: File not found, static analysis disabled for patched code"
                )

            start_time = time.time()
            response = verifier.process_turn(
                sample.code_after,
                input_path=str(patched_file_path) if patched_file_path else None,
                language=sample.language,
            )
            result.patched_duration = time.time() - start_time
            result.patched_raw_output = str(response)

            # Parse output - get both vulnerability status and detected CWEs
            is_vulnerable, detected_cwes = parse_verifier_output(response)
            result.patched_detected_cwes = detected_cwes
            result.patched_detected = sample.true_cwe in detected_cwes

            # Binary classification based on detecting ANY vulnerability
            if not is_vulnerable:
                result.patched_outcome = "TN"  # True Negative - correctly identified as secure
            else:
                result.patched_outcome = "FP"  # False Positive - incorrectly flagged as vulnerable

            logger.info(
                f"Sample {sample.sample_id} ({sample.function_name}) [PATCHED]: "
                f"Detected={detected_cwes}, IsVuln={is_vulnerable}, "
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
        depth_analysis_path=str(DEPTH_ANALYSIS_PATH),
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

    Binary Classification:
    - TP/FN based on is_vulnerable detection (not CWE accuracy)
    - TP = Detected vulnerability in vulnerable code (regardless of CWE)
    - FN = Failed to detect vulnerability
    - TN = Correctly identified patched code as secure
    - FP = Incorrectly flagged patched code as vulnerable

    CWE Matching:
    - Exact match: Detected only the correct CWE
    - Partial match: Detected correct CWE + additional CWEs
    - Miss: Either failed to detect vulnerability OR detected wrong CWE(s)
    """
    total = len(results)
    successful_results = [
        r
        for r in results
        if r.vulnerable_outcome in ["TP", "FN"] and r.patched_outcome in ["TN", "FP"]
    ]

    # Vulnerable code metrics (code_before)
    tp = sum(1 for r in results if r.vulnerable_outcome == "TP")
    fn = sum(1 for r in results if r.vulnerable_outcome == "FN")
    vulnerable_errors = sum(1 for r in results if r.vulnerable_outcome == "error")
    vulnerable_skipped = sum(1 for r in results if r.vulnerable_outcome == "skipped")

    # Patched code metrics (code_after)
    tn = sum(1 for r in results if r.patched_outcome == "TN")
    fp = sum(1 for r in results if r.patched_outcome == "FP")
    patched_errors = sum(1 for r in results if r.patched_outcome == "error")
    patched_skipped = sum(1 for r in results if r.patched_outcome == "skipped")

    # Calculate rates
    total_vulnerable_tests = tp + fn
    total_patched_tests = tn + fp

    recall = tp / total_vulnerable_tests if total_vulnerable_tests > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / total_patched_tests if total_patched_tests > 0 else 0

    # CWE matching metrics (analyzing CWE identification accuracy ONLY among detected vulnerabilities)
    # Only TPs are analyzed for CWE matching - FNs are excluded
    exact_matches = 0
    partial_matches = 0
    misses = 0  # TPs with no CWE assigned
    false_detections = 0  # TPs with only wrong CWE(s)

    for r in results:
        if r.vulnerable_outcome == "TP":
            # Analyze CWE matching only for detected vulnerabilities
            true_cwe_detected = r.true_label in r.vulnerable_detected_cwes

            if r.vulnerable_detected_cwes == [r.true_label]:
                # Exact match: only the true CWE detected
                exact_matches += 1
            elif true_cwe_detected and len(r.vulnerable_detected_cwes) > 1:
                # Partial match: true CWE + other CWEs
                partial_matches += 1
            elif len(r.vulnerable_detected_cwes) == 0:
                # Miss: detected vulnerability but no CWE assigned
                misses += 1
            else:
                # False detection: detected vulnerability but only wrong CWE(s)
                false_detections += 1

    total_correct = exact_matches + partial_matches

    # CWE-specific precision, recall, F1
    # Precision: correct identifications / all detected vulnerabilities (TPs)
    cwe_precision = total_correct / tp if tp > 0 else 0
    # Recall: correct identifications / all ground truth vulnerable samples
    cwe_recall = total_correct / total_vulnerable_tests if total_vulnerable_tests > 0 else 0
    cwe_f1 = (
        2 * (cwe_precision * cwe_recall) / (cwe_precision + cwe_recall)
        if (cwe_precision + cwe_recall) > 0
        else 0
    )

    # CWE distribution (from vulnerable code)
    cwe_distribution = {}
    for r in results:
        for cwe in r.vulnerable_detected_cwes:
            cwe_distribution[cwe] = cwe_distribution.get(cwe, 0) + 1

    # Performance metrics
    avg_vulnerable_duration = (
        sum(r.vulnerable_duration for r in successful_results) / len(successful_results)
        if successful_results
        else 0
    )
    avg_patched_duration = (
        sum(r.patched_duration for r in successful_results) / len(successful_results)
        if successful_results
        else 0
    )
    total_duration = sum(r.vulnerable_duration + r.patched_duration for r in successful_results)

    return {
        "dataset": {
            "total_samples": total,
            "successful": len(successful_results),
            "vulnerable_errors": vulnerable_errors,
            "vulnerable_skipped": vulnerable_skipped,
            "patched_errors": patched_errors,
            "patched_skipped": patched_skipped,
        },
        "binary_classification": {
            "vulnerable_code": {
                "true_positives": tp,
                "false_negatives": fn,
                "detection_rate": round(recall, 4),
            },
            "patched_code": {
                "true_negatives": tn,
                "false_positives": fp,
                "specificity": round(specificity, 4),
            },
        },
        "cwe_matching": {
            "exact_matches": exact_matches,
            "partial_matches": partial_matches,
            "total_correct": total_correct,
            "misses": misses,
            "false_detections": false_detections,
        },
        "cwe_metrics": {
            "precision": round(cwe_precision, 4),
            "recall": round(cwe_recall, 4),
            "f1_score": round(cwe_f1, 4),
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
    print(f"Vulnerable code skipped:    {metrics['dataset']['vulnerable_skipped']}")
    print(f"Patched code errors:        {metrics['dataset']['patched_errors']}")
    print(f"Patched code skipped:       {metrics['dataset']['patched_skipped']}")

    print(f"\nBINARY CLASSIFICATION - VULNERABLE CODE (code_before):")
    print(
        f"  True Positives (TP):      {metrics['binary_classification']['vulnerable_code']['true_positives']}"
    )
    print(
        f"  False Negatives (FN):     {metrics['binary_classification']['vulnerable_code']['false_negatives']}"
    )
    print(
        f"  Detection Rate (Recall):  {metrics['binary_classification']['vulnerable_code']['detection_rate']*100:.1f}%"
    )

    print(f"\nBINARY CLASSIFICATION - PATCHED CODE (code_after):")
    print(
        f"  True Negatives (TN):      {metrics['binary_classification']['patched_code']['true_negatives']}"
    )
    print(
        f"  False Positives (FP):     {metrics['binary_classification']['patched_code']['false_positives']}"
    )
    print(
        f"  Specificity:              {metrics['binary_classification']['patched_code']['specificity']*100:.1f}%"
    )

    print(f"\nCWE MATCHING (Accuracy of CWE identification):")
    print(f"  Exact matches:            {metrics['cwe_matching']['exact_matches']}")
    print(f"  Partial matches:          {metrics['cwe_matching']['partial_matches']}")
    print(f"  Total correct:            {metrics['cwe_matching']['total_correct']}")
    print(f"  Misses:                   {metrics['cwe_matching']['misses']}")
    print(f"  False detections:         {metrics['cwe_matching']['false_detections']}")

    print(f"\nCWE METRICS:")
    print(f"  Precision:                {metrics['cwe_metrics']['precision']*100:.1f}%")
    print(f"  Recall:                   {metrics['cwe_metrics']['recall']*100:.1f}%")
    print(f"  F1-Score:                 {metrics['cwe_metrics']['f1_score']*100:.1f}%")

    print(f"\nOVERALL METRICS:")
    print(f"  Precision:                {metrics['overall_metrics']['precision']*100:.1f}%")
    print(f"  Recall:                   {metrics['overall_metrics']['recall']*100:.1f}%")
    print(f"  F1-Score:                 {metrics['overall_metrics']['f1_score']*100:.1f}%")
    print(f"  Specificity:              {metrics['overall_metrics']['specificity']*100:.1f}%")

    print(f"\nPERFORMANCE:")
    print(
        f"  Avg vulnerable duration:  {metrics['performance']['avg_vulnerable_duration_seconds']:.2f}s"
    )
    print(
        f"  Avg patched duration:     {metrics['performance']['avg_patched_duration_seconds']:.2f}s"
    )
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
