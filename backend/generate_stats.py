import subprocess
import json
import os
import sys

def main():
    print("Installing matplotlib just in case...")
    subprocess.run([sys.executable, "-m", "pip", "install", "matplotlib"], check=False)
    
    import matplotlib.pyplot as plt
    import numpy as np

    print("Running train.py to gather statistical results...")
    # Run with 200 rows for quick test case
    cmd = [sys.executable, "train.py", "--data", "data/", "--max-rows", "200"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    json_start = result.stdout.find('{\n  "model_name":')
    if json_start == -1:
        json_start = result.stdout.find('{')
        
    json_end = result.stdout.rfind('}') + 1
    
    if json_start == -1 or json_end == 0:
        print("Error: Could not find JSON output in stdout.")
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        sys.exit(1)
        
    try:
        json_str = result.stdout[json_start:json_end]
        data = json.loads(json_str)
        comparison = data.get("comparison", [])
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        print("JSON String:", result.stdout[json_start:json_end])
        sys.exit(1)

    labels = []
    accuracy = []
    precision = []
    recall = []
    f1 = []

    for model in comparison:
        labels.append(model['name'])
        accuracy.append(model['accuracy'])
        precision.append(model['precision'])
        recall.append(model['recall'])
        f1.append(model['f1_score'])

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - 1.5*width, accuracy, width, label='Accuracy', color='#4c72b0')
    rects2 = ax.bar(x - 0.5*width, precision, width, label='Precision', color='#dd8452')
    rects3 = ax.bar(x + 0.5*width, recall, width, label='Recall', color='#55a868')
    rects4 = ax.bar(x + 1.5*width, f1, width, label='F1-Score', color='#c44e52')

    ax.set_ylabel('Scores (0 to 1)')
    ax.set_title('Statistical Comparison: Logistic Regression vs MLP vs BERT', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=4)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)

    fig.tight_layout()
    output_path = os.path.abspath("model_comparison_results.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot successfully saved to: {output_path}")

if __name__ == "__main__":
    main()
