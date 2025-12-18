
import json
import os

notebook_path = '/Users/urvinath/Desktop/DiS/Michaelmas/M1/Coursework/un212/new_solution.ipynb'

def update_notebook():
    with open(notebook_path, 'r') as f:
        nb = json.load(f)

    changed = False
    
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = cell['source']
            new_source = []
            for line in source:
                # Update q3 call to pass custom test data
                if 'q3.run_q3(best_params, X_test, y_test, trained_model=trained_model)' in line:
                    print("Adding reload(q3) to notebook...")
                    new_source.append('import importlib\n')
                    new_source.append('importlib.reload(q3)\n')
                    new_source.append('q3.run_q3(best_params, X_test, y_test, trained_model=trained_model)\n')
                    changed = True
                else:
                    new_source.append(line)
            cell['source'] = new_source

    if changed:
        with open(notebook_path, 'w') as f:
            json.dump(nb, f, indent=4)
        print("Notebook updated successfully.")
    else:
        print("No changes needed or targets not found.")

if __name__ == "__main__":
    update_notebook()
