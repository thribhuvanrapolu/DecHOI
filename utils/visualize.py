import joblib
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio  # Updated import
import os

def generate_video_from_pkl(pkl_path, seq_name, output_video_path):
    """
    Generates an MP4 video of the 3D human-object interaction.
    """
    print(f"Loading data from {pkl_path}...")
    data = joblib.load(pkl_path)
    
    if seq_name not in data:
        print(f"Sequence {seq_name} not found!")
        return
        
    seq_data = data[seq_name]
    joints = seq_data['joint']  # Shape: (Frames, 22, 3)
    pc = seq_data['pc']         # Shape: (Frames, 1024, 3)
    num_frames = joints.shape[0]
    
    # Standard SMPL 22-joint bone connections to draw the stick figure
    skeleton_bones = [
        (0,1), (0,2), (0,3), (1,4), (2,5), (3,6), (4,7), (5,8), 
        (6,9), (7,10), (8,11), (9,12), (9,13), (9,14), (12,15), 
        (13,16), (14,17), (16,18), (17,19), (18,20), (19,21)
    ]

    # Create a temporary folder to store the individual image frames
    os.makedirs("temp_frames", exist_ok=True)
    frame_files = []

    print(f"Generating {num_frames} frames...")
    
    # Setup the plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    for t in range(num_frames):
        ax.clear()
        
        # 1. Plot the object point cloud (Blue dots)
        current_pc = pc[t]
        ax.scatter(current_pc[:, 0], current_pc[:, 1], current_pc[:, 2], 
                   c='blue', s=2, alpha=0.5, label='Object')
        
        # 2. Plot the human joints (Red dots)
        current_joints = joints[t]
        ax.scatter(current_joints[:, 0], current_joints[:, 1], current_joints[:, 2], 
                   c='red', s=20, label='Human Joints')
        
        # 3. Draw the human bones (Red lines)
        for bone in skeleton_bones:
            j1, j2 = bone
            ax.plot([current_joints[j1, 0], current_joints[j2, 0]],
                    [current_joints[j1, 1], current_joints[j2, 1]],
                    [current_joints[j1, 2], current_joints[j2, 2]], c='red', linewidth=2)

        # 4. Keep the camera boundaries fixed so the video doesn't jitter
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.5, 1.5])
        ax.set_zlim([0, 2.0])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"Sequence: {seq_name} | Frame: {t}")
        
        # Remove axes for a cleaner look (optional)
        ax.set_axis_off()

        # Save the frame
        frame_path = f"temp_frames/frame_{t:03d}.png"
        plt.savefig(frame_path, bbox_inches='tight')
        frame_files.append(frame_path)
        
    plt.close(fig)

    # 5. Compile the frames into an MP4 video using ImageIO
    print("Stitching frames into MP4...")
    with imageio.get_writer(output_video_path, format='FFMPEG', fps=15, macro_block_size=None) as writer:        
        for frame_path in frame_files:
            image = imageio.imread(frame_path)
            writer.append_data(image)

    # 6. Cleanup temporary frames
    for frame_path in frame_files:
        os.remove(frame_path)
    os.rmdir("temp_frames")

    print(f"Success! Video saved to {output_video_path}")

# --- Run the function ---
if __name__ == "__main__":
    PKL_FILE = "/work/10140/thribhuvanrapolu5/ls6/WORK/dechoi/datasets/omomo_fps15/tmp/train_hoi_motion.pkl"
    # Replace this with any sequence name you saw printed in your terminal earlier
    SEQUENCE_TO_TEST = "sub10_clothesstand_003" 
    OUTPUT_VIDEO = "interaction_visualization.mp4"
    
    generate_video_from_pkl(PKL_FILE, SEQUENCE_TO_TEST, OUTPUT_VIDEO)