
import nbformat
import json

def update_notebook(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    # 1. Update Imports
    found_imports = False
    for cell in nb.cells:
        if cell.cell_type == 'code' and 'import q1' in cell.source:
            if 'import q6' not in cell.source:
                cell.source += "\nimport q6"
                print("Added 'import q6' to imports.")
            found_imports = True
            break
    
    if not found_imports:
        print("Warning: Import cell not found.")

    # 2. Check for Q5 Markdown
    q5_markdown_source = "## Q5: CIFAR-10 Autoencoder Training"
    q5_code_source = "autoencoder, encoder, X_test_cifar, y_test_cifar = q5.run_q5()"
    
    has_q5 = False
    for cell in nb.cells:
        if cell.cell_type == 'markdown' and "Q5" in cell.source:
            has_q5 = True
            # Update title if needed
            cell.source = q5_markdown_source
    
    if not has_q5:
        nb.cells.append(nbformat.v4.new_markdown_cell(q5_markdown_source))
        nb.cells.append(nbformat.v4.new_code_cell(q5_code_source))
        print("Appended Q5 cells.")
    else:
        # Find Q5 code cell and update it
        q5_code_found = False
        for cell in nb.cells:
            if cell.cell_type == 'code' and 'q5.run_q5' in cell.source:
                cell.source = q5_code_source
                q5_code_found = True
        if not q5_code_found:
             nb.cells.append(nbformat.v4.new_code_cell(q5_code_source))
             print("Appended Q5 code cell.")

    # 3. Check for Q6 Markdown
    q6_markdown_source = "## Q6: Latent Space Visualization"
    q6_code_source = "q6.run_q6(encoder, X_test_cifar, y_test_cifar)"
    
    has_q6 = False
    for cell in nb.cells:
        if cell.cell_type == 'markdown' and "Q6" in cell.source:
            has_q6 = True
            cell.source = q6_markdown_source
            
    if not has_q6:
        nb.cells.append(nbformat.v4.new_markdown_cell(q6_markdown_source))
        nb.cells.append(nbformat.v4.new_code_cell(q6_code_source))
        print("Appended Q6 cells.")
    else:
         # Find Q6 code cell and update it
        q6_code_found = False
        for cell in nb.cells:
            if cell.cell_type == 'code' and 'q6.run_q6' in cell.source:
                cell.source = q6_code_source
                q6_code_found = True
        if not q6_code_found:
             nb.cells.append(nbformat.v4.new_code_cell(q6_code_source))
             print("Appended Q6 code cell.")

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print(f"Notebook {notebook_path} structure updated.")

if __name__ == '__main__':
    update_notebook('new_solution.ipynb')
