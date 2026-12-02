import torch
import json

try:
    ck = torch.load("checkpoints/rmt_t_v2_latest.pth", map_location="cpu", weights_only=False)
    print("--- LATEST CHECKPOINT ---")
    print(f"Epoch: {ck.get('epoch')}")
    print(f"Train Loss: {ck.get('train_loss'):.4f}")
    print(f"Train Acc:  {ck.get('train_acc'):.4f}")
    print(f"Val Loss:   {ck.get('val_loss'):.4f}")
    m = ck.get('metrics', {})
    for k, v in m.items():
        print(f"  {k}: {v}")
except Exception as e:
    print(f"Error reading latest: {e}")

try:
    best = torch.load("checkpoints/rmt_t_v2_best.pth", map_location="cpu", weights_only=False)
    print("\n--- BEST CHECKPOINT ---")
    print(f"Epoch: {best.get('epoch')}")
    print(f"Train Acc: {best.get('train_acc'):.4f}")
    m = best.get('metrics', {})
    for k, v in m.items():
        print(f"  {k}: {v}")
except Exception as e:
    print(f"Error reading best: {e}")
