import json
import argparse 
import os 

def load_qasm_from_json(filepath: str) -> str:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find {os.path.abspath(filepath)}")
    with open(filepath, "r") as fp:
        contents = json.load(fp)
    return contents

def save_contents_to_file(contents: str, output_filepath:str) -> None:
    with open(output_filepath,"w") as f:
        f.write(contents)
    return
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--in_file", type=str, help="Input JSON file to extract qasm file from")
    parser.add_argument("-o", "--out_file", type=str, help="Output QASM file to save to")
    
    args = parser.parse_args()
    
    in_file = args.in_file
    out_file = args.out_file
    
    save_contents_to_file(load_qasm_from_json(in_file), out_file)
    
    
        