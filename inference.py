import torch
from model import TrajectoryGenerator, ActionGenerator, ContactDiscriminator


# --- 1. Math Constants ---
def get_ddpm_constants(steps=1000, device='cuda'):
    """Calculates the alpha cumulative products for the noise schedule."""
    beta = torch.linspace(0.0001, 0.02, steps, device=device)
    alpha = 1.0 - beta
    alpha_cumprod = torch.cumprod(alpha, dim=0)
    return alpha_cumprod

# --- 2. The Step-Backwards Function ---
def calculate_previous_step(x_0_pred, x_t, t, alpha_cumprod):
    """
    Steps backward from t to t-1 using the predicted clean data.
    """
    alpha_t = alpha_cumprod[t].view(-1, 1, 1)
    # If t is 0, alpha_t_prev is 1.0 (pure clean data)
    alpha_t_prev = alpha_cumprod[t-1].view(-1, 1, 1) if t > 0 else torch.tensor([1.0], device=x_t.device).view(-1, 1, 1)

    # 1. Extract the estimated noise (epsilon)
    sqrt_alpha_t = torch.sqrt(alpha_t)
    sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
    epsilon_pred = (x_t - sqrt_alpha_t * x_0_pred) / sqrt_one_minus_alpha_t

    # 2. Calculate x_{t-1} using the previous step's constants
    sqrt_alpha_t_prev = torch.sqrt(alpha_t_prev)
    sqrt_one_minus_alpha_t_prev = torch.sqrt(1.0 - alpha_t_prev)
    
    x_t_prev = sqrt_alpha_t_prev * x_0_pred + sqrt_one_minus_alpha_t_prev * epsilon_pred
    
    return x_t_prev

# --- 3. Phase 1 Inference Loop ---
@torch.no_grad()
def generate_trajectory(tg_model, bps, text_emb, start_obj, start_human, goal_obj, steps=1000):
    device = text_emb.device
    batch_size = text_emb.shape[0]
    alpha_cumprod = get_ddpm_constants(steps, device)

    # 1. Start with 120 frames of pure random noise for ALL 78 dimensions
    # Shape: [Batch, 120, 12] and [Batch, 120, 66]
    current_traj_obj = torch.randn(batch_size, 120, 12, device=device)
    current_traj_human = torch.randn(batch_size, 120, 66, device=device)

    # 2. Reverse Denoising Loop
    for t in reversed(range(steps)):
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # 3. Enforce the rules (Anchors)
        # We overwrite the noise at the start and end frames with the clean ground-truth inputs
        current_traj_obj[:, 0, :] = start_obj
        current_traj_human[:, 0, :] = start_human
        current_traj_obj[:, -1, :3] = goal_obj 
        
        # 4. Predict the clean 6-dim paths
        # Output Shape: [Batch, 120, 6] (3 for object path, 3 for human root path)
        predicted_clean_paths = tg_model(current_traj_obj, current_traj_human, bps, text_emb, t_tensor)
        
        # 5. Extract ONLY the 6 noisy path dimensions from our current inputs
        # We concatenate the first 3 indices of the object and the first 3 of the human
        noisy_obj_path = current_traj_obj[:, :, :3]
        noisy_human_path = current_traj_human[:, :, :3]
        current_noisy_paths = torch.cat([noisy_obj_path, noisy_human_path], dim=-1) # Shape: [Batch, 120, 6]
        
        # 6. Do the math to get the slightly less noisy paths for step t-1
        next_noisy_paths = calculate_previous_step(predicted_clean_paths, current_noisy_paths, t, alpha_cumprod)
        
        # 7. Pack the newly denoised 6 paths back into our massive 78-dim tensors
        # The other 72 dimensions representing rotations remain completely random noise!
        current_traj_obj[:, :, :3] = next_noisy_paths[:, :, :3]
        current_traj_human[:, :, :3] = next_noisy_paths[:, :, 3:]
        
    # When the loop finishes, predicted_clean_paths is our perfect, fully clean 3D path.
    return predicted_clean_paths


import torch

@torch.no_grad()
def generate_actions(ag_model, final_clean_paths, bps, text_emb, start_obj, start_human, steps=1000):
    device = text_emb.device
    batch_size = text_emb.shape[0]
    alpha_cumprod = get_ddpm_constants(steps, device) # Using the exact same math function from Phase 1

    # 1. Start with 120 frames of pure random noise for ALL 78 dimensions
    current_action_obj = torch.randn(batch_size, 120, 12, device=device)
    current_action_human = torch.randn(batch_size, 120, 66, device=device)

    # 2. Reverse Denoising Loop
    for t in reversed(range(steps)):
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # 3. DENSE CONDITIONING: The Decoupled Magic
        # We forcefully overwrite the 6 noisy path dimensions with the PERFECT paths from Phase 1
        current_action_obj[:, :, :3] = final_clean_paths[:, :, :3]
        current_action_human[:, :, :3] = final_clean_paths[:, :, 3:6]
        
        # 4. Enforce the Start Anchor
        # Frame 0 must be the exact starting pose so the animation begins flawlessly
        current_action_obj[:, 0, :] = start_obj
        current_action_human[:, 0, :] = start_human
        
        # 5. Predict the fully clean 78 dimensions
        # The AG looks at the perfect paths and the noisy rotations to make its guess
        # Output shape: [Batch, 120, 78]
        predicted_full_poses = ag_model(final_clean_paths, current_action_human, bps, text_emb, t_tensor)
        
        # Split the AG's 78-dim prediction back into human (66) and object (12)
        pred_clean_human = predicted_full_poses[:, :, :66]
        pred_clean_obj = predicted_full_poses[:, :, 66:]
        
        # 6. Extract ONLY the 72 noisy rotation dimensions
        # Object rotations = 9 dimensions, Human rotations = 63 dimensions
        current_noisy_obj_rot = current_action_obj[:, :, 3:]    
        current_noisy_human_rot = current_action_human[:, :, 3:] 
        
        pred_clean_obj_rot = pred_clean_obj[:, :, 3:]
        pred_clean_human_rot = pred_clean_human[:, :, 3:]
        
        # 7. Do the DDPM math to step backwards to t-1
        # We ONLY apply the math to the 72 rotation dimensions!
        next_noisy_obj_rot = calculate_previous_step(pred_clean_obj_rot, current_noisy_obj_rot, t, alpha_cumprod)
        next_noisy_human_rot = calculate_previous_step(pred_clean_human_rot, current_noisy_human_rot, t, alpha_cumprod)
        
        # 8. Pack the newly denoised rotations back into our massive tensors
        current_action_obj[:, :, 3:] = next_noisy_obj_rot
        current_action_human[:, :, 3:] = next_noisy_human_rot

    # When the loop finishes, we glue the perfect paths and the newly predicted perfect rotations together
    final_obj_animation = torch.cat([final_clean_paths[:, :, :3], pred_clean_obj[:, :, 3:]], dim=-1)
    final_human_animation = torch.cat([final_clean_paths[:, :, 3:6], pred_clean_human[:, :, 3:]], dim=-1)
    
    return final_obj_animation, final_human_animation



@torch.no_grad()
def generate_actions_with_guidance(ag_model, final_clean_paths, bps, text_emb, start_obj, start_human, steps=1000):
    device = text_emb.device
    batch_size = text_emb.shape[0]
    alpha_cumprod = get_ddpm_constants(steps, device)
    
    # The strength of our physical correction (alpha)
    guidance_weight = 0.05 

    current_action_obj = torch.randn(batch_size, 120, 12, device=device)
    current_action_human = torch.randn(batch_size, 120, 66, device=device)

    for t in reversed(range(steps)):
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # 1. DENSE CONDITIONING: Lock the 6 path dimensions
        current_action_obj[:, :, :3] = final_clean_paths[:, :, :3]
        current_action_human[:, :, :3] = final_clean_paths[:, :, 3:6]
        
        # 2. Enforce the Start Anchor
        current_action_obj[:, 0, :] = start_obj
        current_action_human[:, 0, :] = start_human
        
        # ==========================================
        # --- START RECONSTRUCTION GUIDANCE ---
        # ==========================================
        
        # A. Temporarily enable gradients for our noisy human input
        with torch.enable_grad():
            current_action_human.requires_grad_(True)
            
            # B. Predict the clean 78 dimensions
            predicted_full_poses = ag_model(final_clean_paths, current_action_human, bps, text_emb, t_tensor)
            
            # Split out human and object
            pred_clean_human = predicted_full_poses[:, :, :66]
            pred_clean_obj = predicted_full_poses[:, :, 66:]
            
            # C. Calculate Physical Errors (You need a Forward Kinematics function here)
            # pseudo-code for the physics check:
            loss_feet = calculate_foot_loss(pred_clean_human) 
            loss_hands = calculate_hand_loss(pred_clean_human, pred_clean_obj, bps)
            total_guidance_loss = loss_feet + loss_hands
            
            # D. Calculate the Gradient (The exact direction to push the joints)
            gradient = torch.autograd.grad(outputs=total_guidance_loss, inputs=current_action_human)[0]
            
        # E. Apply the Correction to the predicted clean pose
        # We detach everything so PyTorch doesn't track the history anymore
        pred_clean_human = pred_clean_human.detach() - (guidance_weight * gradient)
        
        # Lock the corrected tensor so it doesn't require gradients anymore
        current_action_human = current_action_human.detach()
        
        # ==========================================
        # --- END RECONSTRUCTION GUIDANCE ---
        # ==========================================
        
        # 3. Extract ONLY the 72 noisy rotation dimensions
        current_noisy_obj_rot = current_action_obj[:, :, 3:]    
        current_noisy_human_rot = current_action_human[:, :, 3:] 
        
        pred_clean_obj_rot = pred_clean_obj[:, :, 3:]
        pred_clean_human_rot = pred_clean_human[:, :, 3:]
        
        # 4. Do the DDPM math using the mathematically CORRECTED clean poses
        next_noisy_obj_rot = calculate_previous_step(pred_clean_obj_rot, current_noisy_obj_rot, t, alpha_cumprod)
        next_noisy_human_rot = calculate_previous_step(pred_clean_human_rot, current_noisy_human_rot, t, alpha_cumprod)
        
        # 5. Pack the newly denoised rotations back
        current_action_obj[:, :, 3:] = next_noisy_obj_rot
        current_action_human[:, :, 3:] = next_noisy_human_rot

    # Final glue
    final_obj_animation = torch.cat([final_clean_paths[:, :, :3], pred_clean_obj[:, :, 3:]], dim=-1)
    final_human_animation = torch.cat([final_clean_paths[:, :, 3:6], pred_clean_human[:, :, 3:]], dim=-1)
    
    return final_obj_animation, final_human_animation





def run_full_inference():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running on {device}...")

    # 1. Setup Models (Assuming you have your trained models)
    tg_model = TrajectoryGenerator().to(device)
    ag_model = ActionGenerator().to(device)
    tg_model.eval() 
    ag_model.eval()
    
    # class DummyModel(torch.nn.Module):
    #     def forward(self, *args):
    #         return torch.zeros_like(args[1] if args[1].shape[-1] > 12 else torch.cat([args[0][:,:,:3], args[1][:,:,:3]], dim=-1))
    
    # tg_model = DummyModel().to(device)
    # ag_model = DummyModel().to(device)

    # 2. Prepare Inputs (Batch Size of 1)
    print("Preparing inputs...")
    bps = torch.randn(1, 1024, 3, device=device)       # Object geometry
    text_emb = torch.randn(1, 512, device=device)      # Text instruction
    
    # Start and Goal states (Anchors)
    start_obj = torch.randn(1, 12, device=device)      # Object pose at frame 0
    start_human = torch.randn(1, 66, device=device)    # Human pose at frame 0
    goal_obj = torch.randn(1, 3, device=device)        # Object target position at frame 119
    
    steps = 50 # Reduced from 1000 just for a quick test run

    # 3. Run Phase 1: Trajectory Generation
    print("Starting Phase 1: Generating 3D Paths...")
    clean_paths = generate_trajectory(
        tg_model=tg_model, 
        bps=bps, 
        text_emb=text_emb, 
        start_obj=start_obj, 
        start_human=start_human, 
        goal_obj=goal_obj, 
        steps=steps
    )
    print(f"Phase 1 Complete! Output Path Shape: {clean_paths.shape}")

    # 4. Run Phase 2: Action Generation
    print("Starting Phase 2: Generating Joint Rotations...")
    # Note: You can swap 'generate_actions' with 'generate_actions_with_guidance' here
    final_obj_anim, final_human_anim = generate_actions(
        ag_model=ag_model, 
        final_clean_paths=clean_paths, 
        bps=bps, 
        text_emb=text_emb, 
        start_obj=start_obj, 
        start_human=start_human, 
        steps=steps
    )
    
    # 5. Final Output
    print("Phase 2 Complete!")
    print(f"Final Object Animation Shape: {final_obj_anim.shape}")
    print(f"Final Human Animation Shape: {final_human_anim.shape}")

if __name__ == "__main__":
    run_full_inference()