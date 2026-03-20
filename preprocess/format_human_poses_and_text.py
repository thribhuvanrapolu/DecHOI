import os
import torch
import joblib
import numpy as np

def format_human_poses_and_text(pkl_path, output_dir_poses, output_dir_texts, target_frames=120):
    """
    Reads the OMOMO .pkl file, extracts human joint positions and text instructions,
    and pads/truncates joint sequences to the target frame length.
    """
    os.makedirs(output_dir_poses, exist_ok=True)
    os.makedirs(output_dir_texts, exist_ok=True)
    
    print(f"Loading data from {pkl_path}...")
    data = joblib.load(pkl_path)
    print(f"Found {len(data.keys())} sequences. Processing human poses and text...")

    for seq_name, seq_data in data.items():
        try:
            # 1. Extract human joints
            # Shape is usually (Total_Frames, 24, 3)
            joints = seq_data['joint'] 
            num_frames = joints.shape[0]
            
            # Flatten the 24 joints of 3 coordinates each into 72 values per frame
            joints_flattened = joints.reshape(num_frames, -1) 
            tensor_joints = torch.tensor(joints_flattened, dtype=torch.float32)
            
            # 2. Pad or truncate to exactly 120 frames
            if num_frames < target_frames:
                pad_size = target_frames - num_frames
                padding = torch.zeros((pad_size, tensor_joints.shape[1]), dtype=torch.float32)
                tensor_joints = torch.cat([tensor_joints, padding], dim=0)
            elif num_frames > target_frames:
                tensor_joints = tensor_joints[:target_frames, :]
            
            save_pose_path = os.path.join(output_dir_poses, f"{seq_name}_humanpose.pt")
            torch.save(tensor_joints, save_pose_path)
            
            # 3. Extract text instruction
            # The text is inside a list containing a dictionary
            caption = seq_data['text'][0]['caption']
            
            save_text_path = os.path.join(output_dir_texts, f"{seq_name}_text.txt")
            with open(save_text_path, "w") as f:
                f.write(caption)
                
        except Exception as e:
            print(f"Error processing {seq_name}: {e}")

    print("All human poses and texts have been formatted successfully!")

# --- Run the function ---
if __name__ == "__main__":
    PKL_FILE = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/tmp/train_hoi_motion.pkl"
    OUTPUT_POSES = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/processed_human_poses_train"
    OUTPUT_TEXTS = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/processed_texts_train"
    
    format_human_poses_and_text(PKL_FILE, OUTPUT_POSES, OUTPUT_TEXTS)