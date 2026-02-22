import json
import glob

def clean_notebook(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
        
    modified = False
    for cell in nb.get("cells", []):
        if cell["cell_type"] == "markdown":
            new_source = []
            for line in cell["source"]:
                # Remove Markdown horizontal rules '---'
                if line.strip() == "---":
                    modified = True
                    continue
                # Also remove generic AI conclusion prefixes
                if "Feature Engineering Conclusion" in line or "Modeling & Feature Importance Conclusion" in line:
                    line = line.replace("Feature Engineering Conclusion", "Feature Engineering Analysis")
                    line = line.replace("Modeling & Feature Importance Conclusion", "Feature Importance Analysis")
                    modified = True
                new_source.append(line)
            cell["source"] = new_source
            
    if modified:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print(f"Cleaned Markdown in {file_path}")

for nb_file in glob.glob("*.ipynb"):
    clean_notebook(nb_file)
