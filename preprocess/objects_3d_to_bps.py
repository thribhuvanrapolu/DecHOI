import os
import torch
import trimesh
import glob

def create_3d_future_bps_tensors(input_dir, output_dir, num_points=1024):
    """
    Reads .obj files, samples surface points, and saves them as PyTorch tensors.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Find all .obj files in the input directory
    obj_files = glob.glob(os.path.join(input_dir, '*.obj'))
    
    if not obj_files:
        print(f"No .obj files found in {input_dir}")
        return

    print(f"Found {len(obj_files)} objects. Starting conversion...")

    for obj_path in obj_files:
        try:
            # 1. Load the 3D mesh
            # force='mesh' ensures scenes are flattened into a single mesh
            mesh = trimesh.load(obj_path, force='mesh')
            
            # 2. Sample exactly 1024 points from the surface
            points, _ = trimesh.sample.sample_surface(mesh, num_points)
            
            # 3. Convert the numpy array to a PyTorch float32 tensor
            # The shape will be [1024, 3]
            tensor_points = torch.tensor(points, dtype=torch.float32)
            
            # 4. Generate the new filename and save the tensor
            # Example: "00030133.obj" becomes "00030133_bps.pt"
            base_name = os.path.basename(obj_path).replace('.obj', '_bps.pt')
            save_path = os.path.join(output_dir, base_name)
            
            torch.save(tensor_points, save_path)
            print(f"Saved: {save_path}")
            
        except Exception as e:
            print(f"Error processing {obj_path}: {e}")

    print("All Basis Point Sets have been generated successfully!")


import os
import torch
import joblib

def omomo_fps15_format_bps_from_pkl(pkl_path, output_dir):
    """
    Extracts the pre-computed BPS object shape from the OMOMO dataset.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {pkl_path}...")
    data = joblib.load(pkl_path)
    print(f"Found {len(data.keys())} sequences. Extracting BPS...")

    for seq_name, seq_data in data.items():
        try:
            # The shape is (Frames, 1024, 3). 
            # We only need the first frame [0] because the object's local shape doesn't change.
            bps_array = seq_data['pc_bps'][0] 
            
            # Convert to PyTorch tensor
            tensor_bps = torch.tensor(bps_array, dtype=torch.float32)
            
            # Save using the sequence name (e.g., 'sub10_clothesstand_003_bps.pt')
            save_path = os.path.join(output_dir, f"{seq_name}_bps.pt")
            torch.save(tensor_bps, save_path)
            
        except Exception as e:
            print(f"Error processing {seq_name}: {e}")

    print("All training BPS files have been extracted successfully!")

if __name__ == "__main__":
    PKL_FILE = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/tmp/train_hoi_motion.pkl"
    OUTPUT_FOLDER = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/processed_object_bps_train"
    
    omomo_fps15_format_bps_from_pkl(PKL_FILE, OUTPUT_FOLDER)

# --- Run the function ---
# if __name__ == "__main__":
    # Point these to the folder where you extracted your normalized .obj files
    # INPUT_FOLDER = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/3d_future" 
    # OUTPUT_FOLDER = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/3d_future_bps_tensors"
    
    # create_3d_future_bps_tensors(INPUT_FOLDER, OUTPUT_FOLDER)