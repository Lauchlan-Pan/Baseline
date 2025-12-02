"""
Fix indentation in existing HumanEval predictions and re-evaluate
"""
import json
import sys
import argparse
from pathlib import Path

def fix_indentation(code):
    """
    Fix indentation for HumanEval completions.
    Ensures all lines are properly indented for function body (4 spaces).
    """
    if not code.strip():
        return code
    
    lines = code.split('\n')
    fixed_lines = []
    
    for line in lines:
        stripped = line.lstrip()
        if not stripped:  # Empty line
            fixed_lines.append('')
            continue
        
        # Count existing indentation
        indent_count = len(line) - len(stripped)
        
        # If line has no indentation, add 4 spaces (function body indent)
        if indent_count == 0:
            fixed_lines.append('    ' + stripped)
        # If line has some indentation, ensure it's at least 4 spaces
        elif indent_count < 4:
            fixed_lines.append('    ' + stripped)
        else:
            # Keep existing indentation
            fixed_lines.append(line)
    
    return '\n'.join(fixed_lines)

def main():
    parser = argparse.ArgumentParser(description="Fix indentation and re-evaluate HumanEval predictions")
    parser.add_argument("--input_file", type=str, required=True, help="Input predictions file (JSONL)")
    parser.add_argument("--output_file", type=str, required=True, help="Output fixed predictions file (JSONL)")
    args = parser.parse_args()

    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    
    print(f"Fixing indentation in {input_file}...")
    
    predictions = []
    with open(input_file, 'r') as f:
        for line in f:
            pred = json.loads(line)
            pred['completion'] = fix_indentation(pred['completion'])
            predictions.append(pred)
    
    print(f"Fixed {len(predictions)} predictions")
    
    with open(output_file, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')
    
    print(f"Saved to {output_file}")
    
    print("Running evaluation...")
    try:
        from human_eval.evaluation import evaluate_functional_correctness
        
        results = evaluate_functional_correctness(
            str(output_file),
            k=[1],
            n_workers=4,
            timeout=3.0
        )
        
        print(f"Results after indentation fix: pass@1 = {results['pass@1']*100:.2f}%")
    except ImportError:
        print("human_eval not installed. Install via: pip install human_eval")
        sys.exit(1)

if __name__ == '__main__':
    main()
