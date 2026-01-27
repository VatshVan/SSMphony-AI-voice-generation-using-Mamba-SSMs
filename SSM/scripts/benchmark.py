import torch
import time
import matplotlib.pyplot as plt
from models.generator import SSMphonyGenerator

def profile_memory_and_latency(model, seq_lengths, device='cuda'):
    """
    Validates: 'Quantified computational overhead' and 'Inference latency'
    """
    memory_usage = []
    latencies = []
    
    for length in seq_lengths:
        # Mock data for sequence length L
        tokens = torch.randint(0, 1024, (1, length)).to(device)
        spk_id = torch.zeros((1,), dtype=torch.long).to(device)
        
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        start_time = time.time()
        with torch.no_grad():
            _ = model(tokens, spk_id)
        torch.cuda.synchronize()
        
        end_time = time.time()
        
        # Capture Peak VRAM and Time
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) # MB
        memory_usage.append(peak_mem)
        latencies.append(end_time - start_time)
        
        print(f"L={length} | Memory: {peak_mem:.2f}MB | Time: {latencies[-1]:.4f}s")
        
    return memory_usage, latencies

def plot_results(seq_lengths, mamba_mem, transformer_mem):
    plt.figure(figsize=(10, 5))
    plt.plot(seq_lengths, mamba_mem, label='SSMphony (Mamba)', marker='o')
    plt.plot(seq_lengths, transformer_mem, label='Transformer (Attention)', marker='x')
    plt.xlabel('Sequence Length (L)')
    plt.ylabel('Peak VRAM (MB)')
    plt.title('Memory Scaling: Linear (SSM) vs Quadratic (Attention)')
    plt.legend()
    plt.grid(True)
    plt.savefig('vram_scaling.png')

# Example Execution
if __name__ == "__main__":
    # Test lengths from 1k to 100k
    lengths = [1024, 4096, 16384, 32768, 65536]
    
    # Initialize your Mamba model
    # (Assume a config object exists with d_model=512, n_layers=12)
    model = SSMphonyGenerator(config).to('cuda')
    
    mamba_mem, mamba_time = profile_memory_and_latency(model, lengths)
    # Compare these results in your report to show the 'Linear-time complexity'