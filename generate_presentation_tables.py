#!/usr/bin/env python3
"""
Generate presentation tables for PyVul benchmark results.
Compares LLM-only and SATS approaches across different models.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple


def extract_model_name(folder_name: str) -> str:
    """Extract a clean model name from folder name."""
    # Remove 'pyvul_' prefix
    if folder_name.startswith('pyvul_'):
        name = folder_name[6:]
    else:
        name = folder_name

    # Clean up specific model names
    name = name.replace('global.', '').replace('us.', '')
    name = name.replace('anthropic.', '').replace('amazon.', '')
    name = name.replace('moonshotai.', '')

    # Capitalize common patterns
    if 'claude' in name.lower():
        name = name.replace('claude-', 'Claude ')
    if 'nova' in name.lower():
        name = name.replace('nova-', 'Nova ')
    if 'deepseek' in name.lower():
        name = 'DeepSeek ' + name.split('.')[-1]
    if 'qwen' in name.lower():
        name = 'Qwen ' + name.split('.')[-1] if '.' in name else name
    if 'kimi' in name.lower():
        name = name.replace('kimi-', 'Kimi ')

    return name


def calculate_average_alpha(detailed_results_path: str) -> Tuple[float, int]:
    """Calculate average ALPHA score from detailed results."""
    with open(detailed_results_path, 'r') as f:
        detailed_results = json.load(f)

    total_penalty = 0.0
    num_samples = len(detailed_results)

    for sample in detailed_results:
        penalty_details = sample.get('penalty_details', {})
        # Get the first (and usually only) model's penalty
        for model_name, details in penalty_details.items():
            total_penalty += details.get('penalty', 0.0)
            break  # Only one model per folder

    avg_alpha = total_penalty / num_samples if num_samples > 0 else 0.0
    return avg_alpha, num_samples


def calculate_patch_percentages(metrics: Dict) -> Dict[str, float]:
    """
    Calculate patched code identification percentages from metrics.

    Correctly identified = True Negatives (patched code correctly identified as secure)
    Incorrectly identified = False Positives (patched code incorrectly flagged as vulnerable)
    """
    binary_classification = metrics.get('binary_classification', {})
    patched_code = binary_classification.get('patched_code', {})

    true_negatives = patched_code.get('true_negatives', 0)
    false_positives = patched_code.get('false_positives', 0)

    total = true_negatives + false_positives

    return {
        'correct_pct': (true_negatives / total * 100) if total > 0 else 0.0,
        'incorrect_pct': (false_positives / total * 100) if total > 0 else 0.0,
        'correct_count': true_negatives,
        'incorrect_count': false_positives,
        'total': total
    }


def process_benchmark_folder(benchmark_path: str) -> List[Dict]:
    """Process a benchmark folder and extract metrics for all models."""
    results = []

    benchmark_dir = Path(benchmark_path)

    if not benchmark_dir.exists():
        print(f"Warning: {benchmark_path} does not exist")
        return results

    # Iterate through each model folder
    for model_folder in sorted(benchmark_dir.iterdir()):
        if not model_folder.is_dir():
            continue

        model_name = extract_model_name(model_folder.name)

        # File paths
        alpha_detailed = model_folder / "alpha_scores_detailed_results.json"
        metrics_file = model_folder / "metrics.json"

        # Check if all required files exist
        if not all([alpha_detailed.exists(), metrics_file.exists()]):
            print(f"Warning: Missing files in {model_folder.name}")
            continue

        # Calculate ALPHA score (average)
        avg_alpha, num_samples = calculate_average_alpha(str(alpha_detailed))

        # Load CWE metrics
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)

        cwe_metrics = metrics.get('cwe_metrics', {})
        precision = cwe_metrics.get('precision', 0.0)
        recall = cwe_metrics.get('recall', 0.0)
        f1_score = cwe_metrics.get('f1_score', 0.0)

        # Calculate patch identification percentages
        patch_stats = calculate_patch_percentages(metrics)

        results.append({
            'model': model_name,
            'folder_name': model_folder.name,
            'alpha_avg': avg_alpha,
            'num_samples': num_samples,
            'cwe_precision': precision,
            'cwe_recall': recall,
            'cwe_f1': f1_score,
            'patch_correct_pct': patch_stats['correct_pct'],
            'patch_incorrect_pct': patch_stats['incorrect_pct'],
            'patch_correct_count': patch_stats['correct_count'],
            'patch_incorrect_count': patch_stats['incorrect_count']
        })

    return results


def generate_latex_table(llm_only_results: List[Dict], sats_results: List[Dict],
                         output_file: str):
    """Generate a LaTeX table comparing LLM-only and SATS approaches."""

    # Match models between the two approaches by model name (not folder name)
    llm_dict = {r['model']: r for r in llm_only_results}
    sats_dict = {r['model']: r for r in sats_results}

    # Find common models
    common_models = set(llm_dict.keys()) & set(sats_dict.keys())

    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\caption{PyVul Benchmark Results: LLM-Only vs SATS}")
    latex.append("\\vspace{0.3cm}")
    latex.append("\\label{tab:pyvul_results}")
    latex.append("\\resizebox{\\textwidth}{!}{")
    latex.append("\\begin{tabular}{l|cccc|cccc}")
    latex.append("\\hline")
    latex.append("\\multirow{2}{*}{\\textbf{Model}} & \\multicolumn{4}{c|}{\\textbf{LLM-Only}} & \\multicolumn{4}{c}{\\textbf{SATS}} \\\\")
    latex.append("& \\textbf{ALPHA} & \\textbf{Precision (\\%)} & \\textbf{Recall (\\%)} & \\textbf{F1 (\\%)} & \\textbf{ALPHA} & \\textbf{Precision (\\%)} & \\textbf{Recall (\\%)} & \\textbf{F1 (\\%)} \\\\")
    latex.append("\\hline")

    for model_name in sorted(common_models):
        llm = llm_dict[model_name]
        sats = sats_dict[model_name]

        latex.append(f"{llm['model']} & "
                    f"{llm['alpha_avg']:.2f} & "
                    f"{llm['cwe_precision']*100:.1f} & "
                    f"{llm['cwe_recall']*100:.1f} & "
                    f"{llm['cwe_f1']*100:.1f} & "
                    f"{sats['alpha_avg']:.2f} & "
                    f"{sats['cwe_precision']*100:.1f} & "
                    f"{sats['cwe_recall']*100:.1f} & "
                    f"{sats['cwe_f1']*100:.1f} \\\\")

    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("}")
    latex.append("\\end{table}")

    with open(output_file, 'w') as f:
        f.write('\n'.join(latex))

    print(f"LaTeX table saved to {output_file}")


def generate_markdown_table(results: List[Dict], approach_name: str):
    """Generate a Markdown table for presentation."""

    print(f"\n{'='*100}")
    print(f"{approach_name.upper()} RESULTS")
    print(f"{'='*100}\n")

    # Header
    header = f"| {'Model':<30} | {'ALPHA↓':>8} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'Patched Correct':>17} |"
    separator = f"|{'-'*32}|{'-'*10}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*19}|"

    print(header)
    print(separator)

    # Sort by ALPHA score (lower is better)
    sorted_results = sorted(results, key=lambda x: x['alpha_avg'])

    for r in sorted_results:
        print(f"| {r['model']:<30} | "
              f"{r['alpha_avg']:>8.2f} | "
              f"{r['cwe_precision']:>10.3f} | "
              f"{r['cwe_recall']:>10.3f} | "
              f"{r['cwe_f1']:>10.3f} | "
              f"{r['patch_correct_pct']:>15.1f}% |")

    print(f"\nNote: 'Patched Correct' = % of patched code correctly identified as secure (True Negatives)")
    print()


def generate_insights_latex_table(llm_only_results: List[Dict], sats_results: List[Dict],
                                  output_file: str):
    """Generate a LaTeX table showing improvements and insights."""

    # Match models between the two approaches by model name (not folder name)
    llm_dict = {r['model']: r for r in llm_only_results}
    sats_dict = {r['model']: r for r in sats_results}

    # Find common models
    common_models = set(llm_dict.keys()) & set(sats_dict.keys())

    improvements = []
    for model_name in common_models:
        llm = llm_dict[model_name]
        sats = sats_dict[model_name]

        alpha_imp = ((llm['alpha_avg'] - sats['alpha_avg']) / llm['alpha_avg'] * 100) if llm['alpha_avg'] > 0 else 0
        f1_imp = ((sats['cwe_f1'] - llm['cwe_f1']) / llm['cwe_f1'] * 100) if llm['cwe_f1'] > 0 else 0
        recall_imp = ((sats['cwe_recall'] - llm['cwe_recall']) / llm['cwe_recall'] * 100) if llm['cwe_recall'] > 0 else 0
        patch_llm = llm['patch_correct_pct']
        patch_sats = sats['patch_correct_pct']
        patch_change = patch_sats - patch_llm

        improvements.append({
            'model': llm['model'],
            'alpha_imp': alpha_imp,
            'f1_imp': f1_imp,
            'recall_imp': recall_imp,
            'patch_llm': patch_llm,
            'patch_sats': patch_sats,
            'patch_change': patch_change
        })

    # Calculate averages
    avg_alpha_imp = sum(i['alpha_imp'] for i in improvements) / len(improvements)
    avg_f1_imp = sum(i['f1_imp'] for i in improvements) / len(improvements)
    avg_recall_imp = sum(i['recall_imp'] for i in improvements) / len(improvements)

    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\caption{SATS Performance Improvements over LLM-Only Approach}")
    latex.append("\\vspace{0.3cm}")
    latex.append("\\label{tab:sats_improvements}")
    latex.append("\\resizebox{\\textwidth}{!}{")
    latex.append("\\begin{tabular}{l|ccc|cc|c}")
    latex.append("\\hline")
    latex.append("\\textbf{Model} & \\textbf{ALPHA} & \\textbf{F1-Score} & \\textbf{Recall} & \\textbf{Patch Correct} & \\textbf{Patch Correct} & \\textbf{Patch} \\\\")
    latex.append(" & \\textbf{Improv. (\\%)} & \\textbf{Improv. (\\%)} & \\textbf{Improv. (\\%)} & \\textbf{LLM-Only (\\%)} & \\textbf{SATS (\\%)} & \\textbf{Change (\\%)} \\\\")
    latex.append("\\hline")

    for imp in sorted(improvements, key=lambda x: x['alpha_imp'], reverse=True):
        latex.append(f"{imp['model']} & "
                    f"{imp['alpha_imp']:.1f} & "
                    f"{imp['f1_imp']:.1f} & "
                    f"{imp['recall_imp']:.1f} & "
                    f"{imp['patch_llm']:.1f} & "
                    f"{imp['patch_sats']:.1f} & "
                    f"{imp['patch_change']:+.1f} \\\\")

    latex.append("\\hline")
    latex.append(f"\\textbf{{Average}} & "
                f"\\textbf{{{avg_alpha_imp:.1f}}} & "
                f"\\textbf{{{avg_f1_imp:.1f}}} & "
                f"\\textbf{{{avg_recall_imp:.1f}}} & "
                f"--- & --- & --- \\\\")
    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("}")
    latex.append("\\vspace{0.2cm}")
    latex.append("\\begin{minipage}{\\textwidth}")
    latex.append("\\small")
    latex.append("\\textbf{Key Insights:}")
    latex.append("\\begin{itemize}")
    latex.append(f"\\item SATS improves ALPHA scores by {avg_alpha_imp:.1f}\\% on average (lower is better)")
    latex.append(f"\\item F1-Score improves by {avg_f1_imp:.1f}\\% on average")
    latex.append(f"\\item Recall improves by {avg_recall_imp:.1f}\\% on average")
    latex.append("\\item Trade-off: SATS is more aggressive in flagging vulnerabilities (lower patch correct rate)")
    latex.append("\\item This trade-off results in better vulnerability detection (higher recall) and better CWE classification (higher F1)")
    latex.append("\\end{itemize}")
    latex.append("\\end{minipage}")
    latex.append("\\end{table}")

    with open(output_file, 'w') as f:
        f.write('\n'.join(latex))

    print(f"Insights LaTeX table saved to {output_file}")


def generate_csv_table(results: List[Dict], output_file: str, approach_name: str):
    """Generate a CSV file for easy import into Excel/Google Sheets."""

    with open(output_file, 'w') as f:
        # Header
        f.write("Model,Approach,ALPHA_Score,CWE_Precision,CWE_Recall,CWE_F1_Score,"
                "Patched_Correct_%\n")

        # Data rows
        for r in sorted(results, key=lambda x: x['alpha_avg']):
            f.write(f"{r['model']},{approach_name},"
                   f"{r['alpha_avg']:.2f},"
                   f"{r['cwe_precision']:.3f},"
                   f"{r['cwe_recall']:.3f},"
                   f"{r['cwe_f1']:.3f},"
                   f"{r['patch_correct_pct']:.1f}\n")

    print(f"CSV saved to {output_file}")


def main():
    # Define paths
    script_dir = Path(__file__).parent / "ALPHA"
    results_dir = script_dir / "results"

    llm_only_path = results_dir / "pyvul_benchmark_llm-only"
    sats_path = results_dir / "pyvul_benchmark_sats"

    output_dir = script_dir / "presentation_tables"
    output_dir.mkdir(exist_ok=True)

    # Process both benchmark folders
    print("Processing LLM-Only results...")
    llm_only_results = process_benchmark_folder(str(llm_only_path))

    print("Processing SATS results...")
    sats_results = process_benchmark_folder(str(sats_path))

    # Generate Markdown tables
    generate_markdown_table(llm_only_results, "LLM-Only Approach")
    generate_markdown_table(sats_results, "SATS Approach")

    # Generate CSV files
    generate_csv_table(llm_only_results, output_dir / "llm_only_results.csv", "LLM-Only")
    generate_csv_table(sats_results, output_dir / "sats_results.csv", "SATS")

    # Generate LaTeX tables (combined and insights)
    if llm_only_results and sats_results:
        generate_latex_table(llm_only_results, sats_results,
                           output_dir / "comparison_table.tex")
        generate_insights_latex_table(llm_only_results, sats_results,
                                      output_dir / "insights_table.tex")

    # Generate a combined comparison CSV
    with open(output_dir / "combined_comparison.csv", 'w') as f:
        f.write("Model,LLM_ALPHA,LLM_Precision,LLM_Recall,LLM_F1,"
                "SATS_ALPHA,SATS_Precision,SATS_Recall,SATS_F1,"
                "ALPHA_Improvement_%,F1_Improvement_%\n")

        llm_dict = {r['model']: r for r in llm_only_results}
        sats_dict = {r['model']: r for r in sats_results}

        common_models = set(llm_dict.keys()) & set(sats_dict.keys())

        for model_name in sorted(common_models):
            llm = llm_dict[model_name]
            sats = sats_dict[model_name]

            # ALPHA improvement: lower is better, so improvement = (LLM - SATS) / LLM * 100
            alpha_improvement = ((llm['alpha_avg'] - sats['alpha_avg']) / llm['alpha_avg'] * 100) if llm['alpha_avg'] > 0 else 0
            # F1 improvement: higher is better, so improvement = (SATS - LLM) / LLM * 100
            f1_improvement = ((sats['cwe_f1'] - llm['cwe_f1']) / llm['cwe_f1'] * 100) if llm['cwe_f1'] > 0 else 0

            f.write(f"{llm['model']},"
                   f"{llm['alpha_avg']:.2f},{llm['cwe_precision']:.3f},{llm['cwe_recall']:.3f},{llm['cwe_f1']:.3f},"
                   f"{sats['alpha_avg']:.2f},{sats['cwe_precision']:.3f},{sats['cwe_recall']:.3f},{sats['cwe_f1']:.3f},"
                   f"{alpha_improvement:.1f},{f1_improvement:.1f}\n")

    print(f"\nCombined comparison saved to {output_dir / 'combined_comparison.csv'}")
    print(f"\nAll tables generated successfully in: {output_dir}")


if __name__ == "__main__":
    main()
