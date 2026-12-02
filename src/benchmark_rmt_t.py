import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

# Make the official RMT implementation importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RMT_PATH = PROJECT_ROOT / "external" / "RMT" / "classfication_release"
sys.path.insert(0, str(RMT_PATH))

from RMT import VisRetNet  # type: ignore[import-not-found]


def create_rmt_t(num_classes=5):
    """Create the working official RMT-T (RMT_T3 in the source repository)."""
    return VisRetNet(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 8, 2],
        num_heads=[4, 4, 8, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[4, 4, 6, 6],
        mlp_ratios=[3, 3, 3, 3],
        drop_path_rate=0.1,
        chunkwise_recurrents=[True, True, False, False],
        layerscales=[False, False, False, False],
        num_classes=num_classes,
    )


def benchmark_batch_size(batch_size, device, warmup_steps=1, timed_steps=3):
    """Run real forward + backward + optimizer steps and measure time/memory."""
    print(f"\n{'=' * 70}")
    print(f"Testing batch size: {batch_size}")
    print(f"{'=' * 70}")

    model = create_rmt_t(num_classes=5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=True)

    # Fixed synthetic input/labels so every batch-size test is comparable.
    images = torch.randn(
        batch_size, 3, 224, 224, device=device, dtype=torch.float32
    )
    labels = torch.randint(0, 5, (batch_size,), device=device)

    model.train()

    # Reset memory statistics before the actual measurement.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        # Warm-up: initializes CUDA kernels/caches but is not included in timing.
        for _ in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()

        # Reset peak memory after warm-up so reported peak reflects timed steps.
        torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()

        for _ in range(timed_steps):
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        avg_time = elapsed / timed_steps
        peak_allocated = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024**3)

        print(f"Status:          PASS")
        print(f"Average step:    {avg_time:.3f} seconds")
        print(f"Peak allocated:  {peak_allocated:.2f} GB")
        print(f"Peak reserved:   {peak_reserved:.2f} GB")
        print(f"Loss (last):     {loss.item():.4f}")

        return {
            "batch_size": batch_size,
            "status": "PASS",
            "avg_step_sec": avg_time,
            "peak_allocated_gb": peak_allocated,
            "peak_reserved_gb": peak_reserved,
        }

    except torch.cuda.OutOfMemoryError:
        print("Status:          OOM")
        print("This batch size does not fit in available GPU memory.")

        # Clean up after an OOM so the next batch size can still be tested.
        optimizer.zero_grad(set_to_none=True)
        del model, optimizer, criterion, scaler, images, labels
        torch.cuda.empty_cache()

        return {
            "batch_size": batch_size,
            "status": "OOM",
            "avg_step_sec": None,
            "peak_allocated_gb": None,
            "peak_reserved_gb": None,
        }

    except Exception as e:
        print(f"Status:          ERROR")
        print(f"{type(e).__name__}: {e}")

        return {
            "batch_size": batch_size,
            "status": "ERROR",
            "avg_step_sec": None,
            "peak_allocated_gb": None,
            "peak_reserved_gb": None,
        }

    finally:
        # Release model and CUDA memory before testing the next batch size.
        for name in [
            "model",
            "optimizer",
            "criterion",
            "scaler",
            "images",
            "labels",
        ]:
            if name in locals():
                try:
                    del locals()[name]
                except Exception:
                    pass

        torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This benchmark requires an NVIDIA GPU.")

    device = torch.device("cuda")

    print("=" * 70)
    print("RMT-T TRAINING BENCHMARK")
    print("=" * 70)
    print(f"PyTorch:        {torch.__version__}")
    print(f"GPU:            {torch.cuda.get_device_name(0)}")
    print(f"CUDA:           {torch.version.cuda}")
    print("Precision:      Mixed precision (FP16 autocast + GradScaler)")
    print("Input size:     224 x 224")
    print("Classes:        5")
    print("Timed steps:    3")
    print("Warm-up steps:  1")
    print()

    results = []

    for batch_size in [8, 16, 32]:
        result = benchmark_batch_size(batch_size, device)
        results.append(result)

    print(f"\n{'=' * 70}")
    print("FINAL RESULTS")
    print(f"{'=' * 70}")
    print(f"{'Batch':>8} | {'Status':>8} | {'Avg step':>12} | {'Peak alloc':>14} | {'Peak reserved':>15}")
    print("-" * 70)

    for r in results:
        if r["status"] == "PASS":
            print(
                f"{r['batch_size']:>8} | "
                f"{r['status']:>8} | "
                f"{r['avg_step_sec']:>9.3f} sec | "
                f"{r['peak_allocated_gb']:>11.2f} GB | "
                f"{r['peak_reserved_gb']:>12.2f} GB"
            )
        else:
            print(
                f"{r['batch_size']:>8} | "
                f"{r['status']:>8} | "
                f"{'-':>12} | "
                f"{'-':>14} | "
                f"{'-':>15}"
            )

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
