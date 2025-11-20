import json
import os

def save_metadata_index(index_path, entry):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    if os.path.exists(index_path):
        data = json.load(open(index_path))
    else:
        data = []
    data.append(entry)
    json.dump(data, open(index_path, "w"), indent=2)
