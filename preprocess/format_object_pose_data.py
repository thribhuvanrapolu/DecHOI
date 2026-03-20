import os
import torch
import joblib
import numpy as np

def format_object_poses_from_pkl(pkl_path, output_dir, target_frames=120):
    """
    Reads the OMOMO/FullBodyManipulation .pkl file, extracts the 12-value object pose,
    and pads/truncates sequences to the target frame length.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {pkl_path}...")
    # Load the pickle file using joblib
    data = joblib.load(pkl_path)
    print(f"Found {len(data.keys())} sequences. Processing...")

    for seq_name, seq_data in data.items():
        try:
            # 1. Extract translations (X, Y, Z) and rotation matrices
            translations = seq_data['obj_trans']       # Shape: (Total_Frames, 3)
            rot_matrices = seq_data['obj_rot_mat']     # Shape: (Total_Frames, 3, 3)
            
            num_frames = translations.shape[0]
            
            # 2. Flatten the 3x3 rotation matrix to 9 values
            rot_flattened = rot_matrices.reshape(num_frames, 9) # Shape: (Total_Frames, 9)
            
            # 3. Combine position (3) and rotation (9) -> 12 values
            object_poses = np.concatenate([translations, rot_flattened], axis=1)
            
            # 4. Convert to PyTorch tensor
            tensor_poses = torch.tensor(object_poses, dtype=torch.float32)
            
            # 5. Pad or truncate to exactly 120 frames
            if num_frames < target_frames:
                # Create zeros for the missing frames and glue them to the end
                pad_size = target_frames - num_frames
                padding = torch.zeros((pad_size, 12), dtype=torch.float32)
                tensor_poses = torch.cat([tensor_poses, padding], dim=0)
            elif num_frames > target_frames:
                # Truncate any frames past 120
                tensor_poses = tensor_poses[:target_frames, :]
            
            # 6. Save the tensor
            save_path = os.path.join(output_dir, f"{seq_name}_objpose.pt")
            torch.save(tensor_poses, save_path)
            
        except Exception as e:
            print(f"Error processing {seq_name}: {e}")

    print("All object poses have been formatted successfully!")

# --- Run the function ---
if __name__ == "__main__":
    # Point this to your specific training or testing .pkl file
    PKL_FILE = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/tmp/train_hoi_motion.pkl"
    OUTPUT_FOLDER = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/processed_object_poses_train"
    
    format_object_poses_from_pkl(PKL_FILE, OUTPUT_FOLDER)