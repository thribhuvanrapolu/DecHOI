import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import time

from datasets.dechoi_dataset import DecHOIDataset
from utils.config_loader import load_config
from model import TrajectoryGenerator, ActionGenerator, ContactDiscriminator
from transformers import CLIPTokenizer, CLIPTextModel

# --- 1. Noise Schedule ---
def get_noise_params(steps=1000):
    beta = torch.linspace(0.0001, 0.02, steps)
    alpha = 1.0 - beta
    alpha_cumprod = torch.cumprod(alpha, dim=0)
    return alpha_cumprod

def apply_noise(x_0, t, alpha_cumprod):
    noise = torch.randn_like(x_0)
    sqrt_alpha_cumprod = torch.sqrt(alpha_cumprod[t]).view(-1, 1, 1)
    sqrt_one_minus_alpha_cumprod = torch.sqrt(1 - alpha_cumprod[t]).view(-1, 1, 1)
    x_t = sqrt_alpha_cumprod * x_0 + sqrt_one_minus_alpha_cumprod * noise
    return x_t, noise

# --- 2. Forward Kinematics Stub ---
def get_distal_joints(human_pose):
    """
    TODO: Plug in your SMPL-X or Forward Kinematics layer here.
    Input: human_pose (66 values)
    Output: global coordinates of Hands [Batch, 120, 2, 3] and Feet [Batch, 120, 2, 3]
    """
    batch_size, seq_len, _ = human_pose.shape
    dummy_hands = torch.zeros(batch_size, seq_len, 2, 3, device=human_pose.device)
    dummy_feet = torch.zeros(batch_size, seq_len, 2, 3, device=human_pose.device)
    return dummy_hands, dummy_feet

def get_sampled_obj_points(bps):
    """
    TODO: Extract M points from BPS for discriminator evaluation.
    Output shape: [Batch, 120, M, 3]
    """
    batch_size = bps.shape[0]
    # Dummy M=64 points
    return torch.zeros(batch_size, 120, 64, 3, device=bps.device)

# --- 3. Main Training Loop ---
def train():
    config_path = "configs/base_config.yaml"
    config = load_config(config_path)

    dataset_cfg = config['dataset']
    dataset = DecHOIDataset(
        bps_dir=dataset_cfg['bps_dir'],
        obj_pose_dir=dataset_cfg['obj_pose_dir'],
        human_pose_dir=dataset_cfg['human_pose_dir'],
        text_dir=dataset_cfg['text_dir'],
        mean_path=dataset_cfg['mean_path'],
        std_path=dataset_cfg['std_path']
    )

    train_cfg = config['training']
    
    # ---------------------------------------------------------
    # DDP SETUP
    # ---------------------------------------------------------
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    is_distributed = world_size > 1
    
    if is_distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        sampler = DistributedSampler(dataset)
        shuffle = False
    else:
        local_rank = 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=train_cfg['num_workers'],
        drop_last=True
    )

    # Initialize Models
    tg_model = TrajectoryGenerator().to(device)
    ag_model = ActionGenerator().to(device)
    disc_model = ContactDiscriminator(hidden_dim=204).to(device)

    if hasattr(torch, 'compile'):
        if local_rank == 0:
            print("Optimizing models with torch.compile()...")
        tg_model = torch.compile(tg_model)
        ag_model = torch.compile(ag_model)
        disc_model = torch.compile(disc_model)

    if is_distributed:
        tg_model = DDP(tg_model, device_ids=[local_rank], output_device=local_rank)
        ag_model = DDP(ag_model, device_ids=[local_rank], output_device=local_rank)
        disc_model = DDP(disc_model, device_ids=[local_rank], output_device=local_rank)

    if local_rank == 0:
        print("Loading CLIP Text Encoder...")
    
    # Load the Tokenizer and the Model
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_model.eval() # Freeze the model so it doesn't train

    # Optimizers
    opt_tg = optim.Adam(tg_model.parameters(), lr=1e-4) #
    opt_ag = optim.Adam(ag_model.parameters(), lr=1e-4) #
    opt_d = optim.Adam(disc_model.parameters(), lr=2e-5) #

    # Loss Functions
    l1_loss = nn.L1Loss()
    alpha_cumprod = get_noise_params().to(device)
    
    # Loss Weights
    lambda_tg, lambda_ag, lambda_fk = 0.1, 1.0, 1.0 #
    lambda_g = 0.03 # Can be adaptive [0.01, 0.05]

    # --- NEW: Setup Step Counter and Checkpoint Logic ---
    current_step = 0
    max_steps = 580000 #
    save_interval = 10000 
    

    if local_rank == 0:
        start_time = time.time()
        print(f"Starting training on {device} for {max_steps} steps...")

    # The Outer Loop: Keeps restarting the dataloader until we hit 580k steps
    epoch = 0
    while current_step < max_steps:
        if is_distributed:
            sampler.set_epoch(epoch)
            
        for batch_idx, batch in enumerate(train_loader):
            
            # Stop the inner loop if we hit our target
            if current_step >= max_steps:
                break
                
            # Extract Batch Data
            obj_pose = batch['obj_pose'].to(device)
            human_pose = batch['human_pose'].to(device)
            bps = batch['bps'].to(device)
            raw_text_strings = batch['text'] # This is automatically a list of strings

            with torch.no_grad(): # Do not track gradients for CLIP
                # Tokenize the text (converts words to numbers)
                text_inputs = tokenizer(
                    raw_text_strings, 
                    padding=True, 
                    truncation=True, 
                    max_length=77, 
                    return_tensors="pt"
                ).to(device)
                
                # Pass through CLIP to get the embeddings (pooler_output is the 512-dim vector)
                text_emb = clip_model(**text_inputs).pooler_output

            batch_size = obj_pose.shape[0]
            t = torch.randint(0, 1000, (batch_size,), device=device)
            
            # ---------------------------------------------------------
            # PHASE 1: TRAJECTORY GENERATOR (TG)
            # ---------------------------------------------------------
            noisy_obj, _ = apply_noise(obj_pose, t, alpha_cumprod)
            noisy_human, _ = apply_noise(human_pose, t, alpha_cumprod)
            
            # Protect anchors
            noisy_obj[:, 0, :] = obj_pose[:, 0, :]
            noisy_human[:, 0, :] = human_pose[:, 0, :]
            noisy_obj[:, -1, :3] = obj_pose[:, -1, :3]
            
            # Predict & Loss
            pred_traj = tg_model(noisy_obj, noisy_human, bps, text_emb, t)
            gt_traj = torch.cat([obj_pose[:, :, :3], human_pose[:, :, :3]], dim=-1)
            
            loss_tg = l1_loss(pred_traj, gt_traj)
            
            opt_tg.zero_grad()
            loss_tg.backward()
            opt_tg.step()

            # ---------------------------------------------------------
            # PHASE 2: ACTION GENERATOR (AG) & DISCRIMINATOR
            # ---------------------------------------------------------
            # Teacher Forcing: Use clean ground-truth trajectories
            clean_traj_input = gt_traj.clone() 
            
            # AG predicts full clean sequences
            pred_full_poses = ag_model(clean_traj_input, noisy_human, bps, text_emb, t)
            
            # Split output back into object and human poses
            pred_human_pose = pred_full_poses[:, :, :66]
            pred_obj_pose = pred_full_poses[:, :, 66:]
            gt_full_poses = torch.cat([human_pose, obj_pose], dim=-1)
            
            # 1. Base Reconstruction Loss
            loss_ag_recon = l1_loss(pred_full_poses, gt_full_poses)
            
            # 2. Extract Distal Joints for FK and Discriminator
            real_hands, real_feet = get_distal_joints(human_pose)
            pred_hands, pred_feet = get_distal_joints(pred_human_pose)
            obj_points = get_sampled_obj_points(bps)
            
            # FK Loss
            loss_fk = l1_loss(pred_hands, real_hands) + l1_loss(pred_feet, real_feet)

            # 3. Train Discriminator
            real_d_input = torch.cat([real_hands.view(batch_size, 120, -1), real_feet.view(batch_size, 120, -1), obj_points.view(batch_size, 120, -1)], dim=-1)
            pred_d_input = torch.cat([pred_hands.view(batch_size, 120, -1), pred_feet.view(batch_size, 120, -1), obj_points.view(batch_size, 120, -1)], dim=-1)
            
            d_real_scores = disc_model(real_d_input)
            d_fake_scores = disc_model(pred_d_input.detach())
            
            loss_d = torch.mean(F.relu(1.0 - d_real_scores)) + torch.mean(F.relu(1.0 + d_fake_scores))
            
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
            
            # 4. Train Action Generator (Adversarial)
            # --- NEW: Variable typo fixed here ---
            d_fake_scores_for_ag = disc_model(pred_d_input) 
            loss_adv = -torch.mean(d_fake_scores_for_ag) 
            
            loss_ag_total = (lambda_ag * loss_ag_recon) + (lambda_fk * loss_fk) + (lambda_g * loss_adv)
            
            opt_ag.zero_grad()
            loss_ag_total.backward()
            opt_ag.step()

            # --- NEW: Increment Step and Log Progress ---
            current_step += 1

            if current_step % 100 == 0 and local_rank == 0:
                print(f"Step {current_step}/{max_steps} | TG Loss: {loss_tg.item():.4f} | AG Recon: {loss_ag_recon.item():.4f} | D Loss: {loss_d.item():.4f}")

            # --- NEW: Save Checkpoints ---
            if (current_step % save_interval == 0 or current_step == max_steps) and local_rank == 0:
                checkpoint = {
                    'step': current_step,
                    'tg_state_dict': tg_model.module.state_dict() if is_distributed else tg_model.state_dict(),
                    'ag_state_dict': ag_model.module.state_dict() if is_distributed else ag_model.state_dict(),
                    'disc_state_dict': disc_model.module.state_dict() if is_distributed else disc_model.state_dict(),
                    'opt_tg': opt_tg.state_dict(),
                    'opt_ag': opt_ag.state_dict(),
                    'opt_d': opt_d.state_dict(),
                    
                    # --- ADDED: Saving the loss values ---
                    'loss_tg': loss_tg.item(),
                    'loss_ag_recon': loss_ag_recon.item(),
                    'loss_d': loss_d.item(),
                    'loss_ag_total': loss_ag_total.item()
                }
                os.makedirs('checkpoints', exist_ok=True)
                torch.save(checkpoint, f"checkpoints/dechoi_step_{current_step}.pt")
                print(f"--> Saved checkpoint at step {current_step} with TG Loss: {loss_tg.item():.4f}")
        
        epoch += 1

    if local_rank == 0:
        end_time = time.time()
        total_seconds = end_time - start_time
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
        print(f"Training completed in: {hours}h {minutes}m {seconds:.2f}s")
        
    if is_distributed:
        dist.destroy_process_group()

if __name__ == "__main__":
    train()
