# PyVul Dataset Testing with ALPHA Evaluation

This script evaluates BlueTWIZ Verifier on the PyVul dataset and uses ALPHA metrics for vulnerability detection assessment.

## Overview

The script:
1. **Loads PyVul dataset** from `function_level_dataset.out` and `commits_cwe_map.json`
2. **Filters by language**: TypeScript, Python, JavaScript (configurable)
3. **Tests both versions**:
   - `code_before`: Vulnerable code (should detect vulnerability)
   - `code_after`: Patched code (should NOT detect vulnerability)
4. **Supports consistent subset selection** for cross-model comparison
5. **Runs ALPHA evaluation** on vulnerable code detection only

## Usage

### Basic Usage (All Samples)

```bash
cd testing/ALPHA/ALPHA
python pyvul_verifier_test.py --output results/pyvul_model1
```

### Consistent Subset Selection (Recommended for Model Comparison)

To compare different models fairly, use the same subset:

```bash
# Test Model 1
python pyvul_verifier_test.py \
  --subset-size 100 \
  --subset-seed 42 \
  --output results/pyvul_model1

# Test Model 2 (same samples!)
python pyvul_verifier_test.py \
  --subset-size 100 \
  --subset-seed 42 \
  --output results/pyvul_model2
```

**Key**: Use the **same `--subset-size` and `--subset-seed`** across runs to ensure identical sample selection.

### Custom Language Filter

```bash
python pyvul_verifier_test.py \
  --languages Python JavaScript \
  --subset-size 50 \
  --output results/pyvul_js_py
```

### Parallel Processing

```bash
python pyvul_verifier_test.py \
  --subset-size 200 \
  --workers 8 \
  --output results/pyvul_fast
```

### Skip ALPHA Evaluation

If you only want verifier metrics without ALPHA:

```bash
python pyvul_verifier_test.py \
  --subset-size 100 \
  --skip-alpha \
  --output results/pyvul_quick
```

## Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--output` | Output directory | `results/pyvul_{model_id}` |
| `--subset-size` | Number of samples to test (consistent selection) | All samples |
| `--subset-seed` | Seed for deterministic subset selection | `42` |
| `--languages` | Languages to include | `TypeScript Python JavaScript` |
| `--workers` | Number of parallel workers | `4` |
| `--skip-alpha` | Skip ALPHA evaluation | `False` |

## Output Files

All files are saved to the specified output directory:

```
results/pyvul_model1/
├── verification_results.json      # Detailed results for both code versions
├── metrics.json                   # Comprehensive metrics
├── selected_samples.json          # Sample IDs used (if --subset-size specified)
├── alpha_predictions.json         # ALPHA format predictions (vulnerable code only)
├── alpha_scores.json             # ALPHA evaluation scores
└── alpha_scores_detailed_results.json  # Detailed ALPHA results
```

### verification_results.json Structure

```json
[
  {
    "sample_index": 0,
    "function_name": "parse_xml",
    "true_label": "CWE-020",
    "language": "Python",
    "commit_url": "https://...",
    
    "vulnerable_detected": true,
    "vulnerable_detected_cwes": ["CWE-020", "CWE-611"],
    "vulnerable_outcome": "TP",
    "vulnerable_duration": 2.5,
    
    "patched_detected": false,
    "patched_detected_cwes": [],
    "patched_outcome": "TN",
    "patched_duration": 1.8
  }
]
```

### Outcomes

**Vulnerable Code (`code_before`)**:
- `TP` (True Positive): Correctly detected the vulnerability
- `FN` (False Negative): Missed the vulnerability
- `error`: Exception occurred

**Patched Code (`code_after`)**:
- `TN` (True Negative): Correctly identified as secure
- `FP` (False Positive): Incorrectly flagged as vulnerable
- `error`: Exception occurred

## Metrics Explained

### Vulnerable Code Metrics
- **Recall (Detection Rate)**: TP / (TP + FN) - How many vulnerabilities were detected
- **True Positives**: Correctly detected vulnerabilities in vulnerable code

### Patched Code Metrics
- **Specificity**: TN / (TN + FP) - How many secure patches were correctly recognized
- **True Negatives**: Correctly identified patched code as secure

### Overall Metrics
- **Precision**: TP / (TP + FP) - Of all detections, how many were correct
- **F1-Score**: Harmonic mean of precision and recall
- **Specificity**: Ability to identify truly secure code

## ALPHA Evaluation

ALPHA (Agile Lightweight Practical Hierarchical Assessment) evaluates vulnerability detection using hierarchical CWE relationships.

**Important**: ALPHA only evaluates detection on **vulnerable code** (`code_before`). The patched code metrics are tracked separately for completeness but don't affect ALPHA scores.

## Cross-Model Comparison Example

```bash
# Test 3 different models on the same 200 samples
for model in model1 model2 model3; do
  python pyvul_verifier_test.py \
    --subset-size 200 \
    --subset-seed 42 \
    --output results/pyvul_${model} \
    --workers 6
done

# Compare results
python -c "
import json
from pathlib import Path

for model in ['model1', 'model2', 'model3']:
    with open(f'results/pyvul_{model}/metrics.json') as f:
        m = json.load(f)
        print(f'{model}:')
        print(f'  Recall: {m[\"overall_metrics\"][\"recall\"]:.2%}')
        print(f'  Precision: {m[\"overall_metrics\"][\"precision\"]:.2%}')
        print(f'  F1: {m[\"overall_metrics\"][\"f1_score\"]:.2%}')
        print()
"
```

## Reproducibility

The `--subset-seed` ensures deterministic sample selection:
- Same seed + same subset size = **identical samples** across runs
- Different projects can share the same test set
- Fair comparison between different models/configurations

The `selected_samples.json` file contains the exact sample IDs used, allowing you to verify consistency or manually inspect specific samples.

## Requirements

- PyVul dataset at: `data/raw/PyVul/dataset/`
  - `function_level_dataset.out`
  - `commits_cwe_map.json`
- ALPHA evaluation files at: `testing/ALPHA/ALPHA/`
  - `eda_results.json`
  - `depth_analysis/cwe_depths.json`

## Differences from SecurityEval Test

| Feature | SecurityEval | PyVul |
|---------|-------------|-------|
| Dataset size | ~800 samples | ~thousands |
| Code versions | Only vulnerable | Vulnerable + Patched |
| Languages | Python only | Python, JavaScript, TypeScript |
| CWE mapping | Extracted from filename | Separate JSON mapping file |
| Subset selection | Not available | Built-in with determinism |
| Metrics | Detection only (TP, FN) | Full 2x2 matrix (TP, FN, TN, FP) |
