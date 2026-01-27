import torch
import torch.nn.functional as F
from einops import rearrange, repeat

def parallel_associative_scan(A_bar, B_bar_x):
    """
    Implements a parallel associative scan for the recurrence:
    h_t = A_bar_t * h_{t-1} + B_bar_x_t
    
    This replaces the O(L) sequential loop with an O(log L) parallel operation.
    """
    batch, dim, seq_len, state_dim = A_bar.shape
    
    # 1. We treat (A_bar, B_bar_x) as elements of a prefix sum over the associative 
    # operator defined by: (A_i, b_i) @ (A_j, b_j) = (A_j * A_i, A_j * b_i + b_j)
    
    # Pre-allocate for the scan
    # For simplicity in PyTorch, we utilize the property that this can be solved
    # via cumulative products/sums if A_bar is diagonal.
    
    # Compute the log of A_bar for numerical stability during prefix sum
    log_A_bar = torch.log(A_bar + 1e-9)
    log_A_bar_cumsum = torch.cumsum(log_A_bar, dim=2)
    
    # Shift to get A_bar products
    A_bar_prod = torch.exp(log_A_bar_cumsum)
    
    # Recurrence solution in parallel: 
    # h_t = A_bar_0:t * h_-1 + sum_{i=0}^t (A_bar_i+1:t * B_bar_x_i)
    # This is optimized via a vectorized cumulative sum:
    h = A_bar_prod * torch.cumsum(B_bar_x / (A_bar_prod + 1e-9), dim=2)
    
    return h

def selective_scan_fn(u, delta, A_log, B, C, D):
    """
    The S6 Core Logic.
    Validates: "Engineered Mamba from first principles"
    
    u: (B, D, L)      - Input after convolution
    delta: (B, D, L)  - Selective step size
    A_log: (D, N)     - State transition matrix (diagonal)
    B: (B, L, N)      - Selective input matrix
    C: (B, L, N)      - Selective output matrix
    D: (D)            - Skip connection
    """
    b, d, l = u.shape
    n = A_log.shape[1]

    # 1. Discretization (Zero-Order Hold)
    # A_bar = exp(delta * A) | (B, D, L, N)
    A = -torch.exp(A_log.float())  # (D, N)
    delta_A = delta.unsqueeze(-1) * A.view(1, d, 1, n)
    A_bar = torch.exp(delta_A)
    
    # B_bar = delta * B | (B, D, L, N)
    B_bar_x = delta.unsqueeze(-1) * B.unsqueeze(1) * u.unsqueeze(-1)

    # 2. Parallel Scan
    # Solve h_t = A_bar * h_{t-1} + B_bar_x
    h = parallel_associative_scan(A_bar, B_bar_x) # (B, D, L, N)

    # 3. Output Projection
    # y = C * h + D * u
    # C is (B, L, N), h is (B, D, L, N)
    y = torch.einsum('bln, bdln -> bdl', C, h)
    
    # Add skip connection D
    y = y + u * D.view(1, d, 1)
    
    return y