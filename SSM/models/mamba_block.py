import torch
import torch.nn as nn
import torch.nn.functional as F

class MambaVoiceBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_model = config.d_model
        self.d_state = config.d_state
        self.expand = config.expand
        self.d_inner = int(self.expand * self.d_model)

        # Selection Mechanism Projections
        # Validates: "Engineered Mamba from first principles"
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + config.dt_rank, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, self.d_inner, bias=True)

        # Parameters for Discretization (A matrix)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.d_state + 1).float()))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Local Context Extraction
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=config.d_conv, 
                                groups=self.d_inner, padding=config.d_conv - 1)

    def forward(self, x, speaker_embedding):
        """
        x: (Batch, Length, Dim) - Input Audio Tokens
        speaker_embedding: (Batch, Dim) - Target Voice conditioning
        """
        # Inject "Celebrity" conditioning via residual addition
        x = x + speaker_embedding.unsqueeze(1)
        
        # Branching: SSM Path and Gating Path
        res = x
        x = self.in_proj(x)
        x, gate = x.chunk(2, dim=-1)

        # 1. 1D Convolution (Local dependencies)
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :res.shape[1]]
        x = F.silu(x).transpose(1, 2)

        # 2. Selectivity (Computing B, C, and Delta)
        # This is where the model 'selects' information based on input
        x_vars = self.x_proj(x) 
        dt, B, C = torch.split(x_vars, [config.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))

        # 3. Execution (The Selective Scan)
        y = self.selective_scan_fn(x, dt, self.A_log, B, C, self.D)
        
        # 4. Final Output Projection
        out = self.out_proj(y * F.silu(gate))
        return out + res