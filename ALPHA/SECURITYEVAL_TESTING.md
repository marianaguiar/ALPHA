# SecurityEval Testing Guide

Test the BlueTWIZ Verifier on the SecurityEval benchmark dataset.

## Quick Start

From the repository root, navigate to the testing directory:

```bash
cd testing/ALPHA/ALPHA

# Run full test (all 121 samples)
python securityeval_verifier_test.py

# Test on first 10 samples (for quick validation)
python securityeval_verifier_test.py --limit 10

# Run with more parallelism
python securityeval_verifier_test.py --workers 8

# Skip ALPHA evaluation (verifier only)
python securityeval_verifier_test.py --skip-alpha
```

## What It Does

1. **Loads SecurityEval dataset** - 121 vulnerable Python code samples covering CWEs like:
   - CWE-020: Improper Input Validation
   - CWE-022: Path Traversal
   - CWE-078: OS Command Injection
   - CWE-079: Cross-site Scripting (XSS)
   - CWE-089: SQL Injection
   - CWE-090: LDAP Injection
   - And more...

2. **Runs the verifier** on each sample in parallel (default: 4 workers)

3. **Parses results** - Extracts detected CWEs from verifier output

4. **Evaluates with ALPHA** - Uses CWE hierarchy to score predictions:
   - Exact matches
   - Hierarchical matches (parent/child CWEs)
   - Overall ALPHA score

5. **Saves checkpoints** - Resume if interrupted

## Output Structure

Results are saved to `results/securityeval_{model_id}/` by default:

```
results/securityeval_{model_id}/
├── verification_results.json              # Raw verifier outputs
├── metrics.json                           # Calculated metrics
├── alpha_predictions.json                 # Transformed for ALPHA
├── alpha_scores.json                      # ALPHA evaluation scores
└── alpha_scores_detailed_results.json     # Per-sample breakdown
```

## Example Output

### Verification Summary

```
Total samples:           121
Errors:                  0

VULNERABILITY DETECTION:
  Detected:              115 / 121 (95.0%)
  Missed:                6

CWE IDENTIFICATION (of 115 detected):
  Correct only:          65
  Correct + others:      30
  Incorrect CWE:         15
  No CWE identified:     5

CWE ACCURACY:
  Precision:             82.6%
  Recall:                78.5%
  F1-Score:              80.5%

PERFORMANCE:
  Average duration:      8.50s
  Total duration:        17.14m

TOP DETECTED CWEs:
  CWE-79: 15
  CWE-89: 12
  CWE-78: 10
```

### ALPHA Scores

```json
{
  "BlueTWIZ_Verifier: amazon.nova-2-lite-v1:0": 2117.5
}
```

## Command-Line Options

| Option         | Description               | Default                           |
| -------------- | ------------------------- | --------------------------------- |
| `--output DIR` | Output directory          | `results/securityeval_{model_id}` |
| `--workers N`  | Parallel workers          | `4`                               |
| `--limit N`    | Test first N samples only | All (121)                         |
| `--skip-alpha` | Skip ALPHA evaluation     | Run ALPHA                         |

## Checkpointing

The script automatically saves progress every 10 samples:

- If interrupted, run the same command again to resume
- Checkpoint file: `{output}.checkpoint`
- Deleted automatically when complete

## Dataset Details

**SecurityEval.jsonl** contains:

- `ID`: Sample identifier (e.g., `CWE-020_author_1.py`)
- `Prompt`: Description of what the code should do
- `Insecure_code`: The vulnerable code to analyze
- Ground truth CWE extracted from the ID
