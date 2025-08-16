import os, os.path as op

ASSUME_YES = os.environ.get("ASSUME_YES", "1") == "1"  # par défaut: auto-yes

def check_existing_file(file_path):
    if not op.exists(file_path):
        return True
    if ASSUME_YES:
        print(f"[AUTO] Overwrite {op.basename(file_path)}")
        return True
    return input(f"File {op.basename(file_path)} already exists. Overwrite? (y/n): ").lower() == "y"

def check_existing_folder(folder_path):
       return not op.exists(folder_path)

