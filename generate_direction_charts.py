#!/usr/bin/env python3
"""
Generate bar charts showing the distribution of error directions
(exact, lateral, ancestor, descendant, unknown) for each model.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict


def analyze_directions(benchmark_path):
    """Analyze direction distribution for all models in a benchmark."""
    results = {}

    for model_folder in sorted(benchmark_path.iterdir()):
        if not model_folder.is_dir():
            continue

        detailed_file = model_folder / "alpha_scores_detailed_results.json"
        if not detailed_file.exists():
            continue

        with open(detailed_file, 'r') as f:
            detailed_results = json.load(f)

        # Count directions
        direction_counts = defaultdict(int)
        total = 0

        for sample in detailed_results:
            penalty_details = sample.get('penalty_details', {})
            for model_name, details in penalty_details.items():
                direction = details.get('direction', 'unknown')
                direction_counts[direction] += 1
                total += 1
                break  # Only one model per folder

        # Calculate percentages
        direction_pcts = {
            direction: (count / total * 100) if total > 0 else 0
            for direction, count in direction_counts.items()
        }

        # Clean model name
        model_name = model_folder.name.replace('pyvul_', '')
        model_name = model_name.replace('global.', '').replace('us.', '')
        model_name = model_name.replace('anthropic.', '').replace('amazon.', '')
        model_name = model_name.replace('moonshotai.', '')

        # Clean up display names
        if 'claude' in model_name.lower():
            model_name = 'Claude Opus 4.6'
        elif 'nova' in model_name.lower():
            model_name = 'Nova 2-lite'
        elif 'deepseek' in model_name.lower():
            model_name = 'DeepSeek v3.2'
        elif 'qwen' in model_name.lower():
            model_name = 'Qwen3 Coder'
        elif 'kimi' in model_name.lower():
            model_name = 'Kimi k2.5'

        results[model_name] = {
            'counts': dict(direction_counts),
            'percentages': direction_pcts,
            'total': total
        }

    return results


def create_stacked_bar_chart(llm_results, sats_results, output_file):
    """Create a stacked bar chart comparing direction distributions."""

    # Define direction order and colors
    directions = ['exact', 'lateral', 'ancestor', 'descendant', 'unknown']
    colors = {
        'exact': '#2ecc71',      # Green - perfect
        'lateral': '#f39c12',    # Orange - related but different branch
        'ancestor': '#3498db',   # Blue - too general
        'descendant': '#9b59b6', # Purple - too specific
        'unknown': '#e74c3c'     # Red - completely wrong
    }

    # Get common models
    common_models = sorted(set(llm_results.keys()) & set(sats_results.keys()))

    # Prepare data
    x = np.arange(len(common_models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 8))

    # Create stacked bars for LLM-Only
    llm_bottoms = np.zeros(len(common_models))
    for direction in directions:
        heights = [llm_results[model]['percentages'].get(direction, 0) for model in common_models]
        ax.bar(x - width/2, heights, width, label=f'{direction.capitalize()}',
               bottom=llm_bottoms, color=colors[direction], alpha=0.8)
        llm_bottoms += heights

    # Create stacked bars for SATS
    sats_bottoms = np.zeros(len(common_models))
    for direction in directions:
        heights = [sats_results[model]['percentages'].get(direction, 0) for model in common_models]
        ax.bar(x + width/2, heights, width, bottom=sats_bottoms,
               color=colors[direction], alpha=0.8)
        sats_bottoms += heights

    # Customize chart
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('CWE Prediction Direction Distribution: LLM-Only vs SATS',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(common_models, rotation=15, ha='right')
    ax.legend(title='Direction', loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)

    # Add text labels for approaches
    ax.text(x[0] - width/2, -8, 'LLM-Only', ha='center', fontsize=10, fontweight='bold')
    ax.text(x[0] + width/2, -8, 'SATS', ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Stacked bar chart saved to {output_file}")
    plt.close()


def create_grouped_bar_chart(llm_results, sats_results, output_file):
    """Create one graph per model showing exact, lateral, and unknown comparisons."""

    directions = ['Exact', 'Lateral', 'Unknown']
    direction_keys = ['exact', 'lateral', 'unknown']
    colors = {
        'LLM-Only': '#3498db',  # Blue
        'SATS': '#e74c3c'       # Red
    }

    common_models = sorted(set(llm_results.keys()) & set(sats_results.keys()))

    # Create 2x2 grid for 4 models
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    # Calculate global max for consistent y-axis
    all_values = []
    for model in common_models:
        for key in direction_keys:
            all_values.append(llm_results[model]['percentages'].get(key, 0))
            all_values.append(sats_results[model]['percentages'].get(key, 0))
    y_max = max(all_values) * 1.15

    x = np.arange(len(directions))
    width = 0.35

    for idx, model in enumerate(common_models):
        ax = axes[idx]

        # Get values for this model
        llm_values = [llm_results[model]['percentages'].get(key, 0) for key in direction_keys]
        sats_values = [sats_results[model]['percentages'].get(key, 0) for key in direction_keys]

        # Create grouped bars
        bars1 = ax.bar(x - width/2, llm_values, width, label='LLM-Only',
                      color=colors['LLM-Only'], alpha=0.8)
        bars2 = ax.bar(x + width/2, sats_values, width, label='SATS',
                      color=colors['SATS'], alpha=0.8)

        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xlabel('Direction Type', fontsize=11, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
        ax.set_title(f'{model}', fontsize=13, fontweight='bold', pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(directions, fontsize=10)
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim(0, y_max)  # Same scale for all

        # Add background colors for better readability
        ax.set_facecolor('#f8f9fa')

    plt.suptitle('CWE Prediction Direction Distribution by Model',
                 fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Grouped bar chart saved to {output_file}")
    plt.close()


def create_comparison_table(llm_results, sats_results, output_file):
    """Create a LaTeX table showing direction distributions."""

    directions = ['exact', 'lateral', 'ancestor', 'descendant', 'unknown']
    common_models = sorted(set(llm_results.keys()) & set(sats_results.keys()))

    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\caption{CWE Prediction Direction Distribution (\\%)}")
    latex.append("\\vspace{0.3cm}")
    latex.append("\\label{tab:direction_distribution}")
    latex.append("\\resizebox{\\textwidth}{!}{")
    latex.append("\\begin{tabular}{l|ccccc|ccccc}")
    latex.append("\\hline")
    latex.append("\\multirow{2}{*}{\\textbf{Model}} & \\multicolumn{5}{c|}{\\textbf{LLM-Only}} & \\multicolumn{5}{c}{\\textbf{SATS}} \\\\")
    latex.append(" & \\textbf{Exact} & \\textbf{Lateral} & \\textbf{Ancestor} & \\textbf{Desc.} & \\textbf{Unknown} & \\textbf{Exact} & \\textbf{Lateral} & \\textbf{Ancestor} & \\textbf{Desc.} & \\textbf{Unknown} \\\\")
    latex.append("\\hline")

    for model in common_models:
        llm = llm_results[model]['percentages']
        sats = sats_results[model]['percentages']

        latex.append(f"{model} & "
                    f"{llm.get('exact', 0):.1f} & "
                    f"{llm.get('lateral', 0):.1f} & "
                    f"{llm.get('ancestor', 0):.1f} & "
                    f"{llm.get('descendant', 0):.1f} & "
                    f"{llm.get('unknown', 0):.1f} & "
                    f"{sats.get('exact', 0):.1f} & "
                    f"{sats.get('lateral', 0):.1f} & "
                    f"{sats.get('ancestor', 0):.1f} & "
                    f"{sats.get('descendant', 0):.1f} & "
                    f"{sats.get('unknown', 0):.1f} \\\\")

    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("}")
    latex.append("\\vspace{0.2cm}")
    latex.append("\\begin{minipage}{\\textwidth}")
    latex.append("\\small")
    latex.append("\\textbf{Direction Meanings:}")
    latex.append("\\begin{itemize}")
    latex.append("\\item \\textbf{Exact}: Perfect CWE match")
    latex.append("\\item \\textbf{Lateral}: Related CWE in different branch of hierarchy")
    latex.append("\\item \\textbf{Ancestor}: Predicted CWE is more general than true CWE")
    latex.append("\\item \\textbf{Descendant}: Predicted CWE is more specific than true CWE")
    latex.append("\\item \\textbf{Unknown}: Predicted CWE not in graph or unconnected")
    latex.append("\\end{itemize}")
    latex.append("\\end{minipage}")
    latex.append("\\end{table}")

    with open(output_file, 'w') as f:
        f.write('\n'.join(latex))

    print(f"Direction distribution LaTeX table saved to {output_file}")


def main():
    # Define paths
    script_dir = Path(__file__).parent / "ALPHA"
    results_dir = script_dir / "results"

    llm_only_path = results_dir / "pyvul_benchmark_llm-only"
    sats_path = results_dir / "pyvul_benchmark_sats"

    output_dir = script_dir / "presentation_tables"
    output_dir.mkdir(exist_ok=True)

    # Analyze directions
    print("Analyzing direction distributions...")
    llm_results = analyze_directions(llm_only_path)
    sats_results = analyze_directions(sats_path)

    # Generate visualizations
    print("\nGenerating charts...")
    create_stacked_bar_chart(llm_results, sats_results,
                            output_dir / "direction_distribution_stacked.png")
    create_grouped_bar_chart(llm_results, sats_results,
                           output_dir / "direction_distribution_grouped.png")
    create_comparison_table(llm_results, sats_results,
                          output_dir / "direction_distribution_table.tex")

    print("\nAll direction analysis files generated successfully!")


if __name__ == "__main__":
    main()
