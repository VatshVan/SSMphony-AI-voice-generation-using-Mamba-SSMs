import torch
import torch.nn as nn
from .mamba_block import MambaVoiceBlock

class SSMphonyGenerator(nn.Module):
    """
    Main Generative backbone for Voice Conversion.
    Validates: 'Architected text-free frameworks' & 'AI voice generation'
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 1. Discrete Code Embedding (Validates: 'mappings for discrete codes')
        # vocab_size is the codebook size of EnCodec (typically 1024)
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        
        # 2. Celebrity/Speaker Conditioning
        # Maps Speaker IDs to the same latent space as audio tokens
        self.speaker_embedding = nn.Embedding(config.num_speakers, config.d_model)
        
        # 3. Mamba Backbone (Stack of Selective SSMs)
        self.layers = nn.ModuleList([
            MambaVoiceBlock(config) for _ in range(config.n_layers)
        ])
        
        # 4. Final Norm and Projection (to predict the next discrete code)
        self.norm_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying for better convergence in discrete spaces
        self.lm_head.weight = self.embedding.weight

    def forward(self, tokens, speaker_ids):
        """
        tokens: (Batch, Seq_Len) - Discrete indices from EnCodec
        speaker_ids: (Batch,) - Target Celebrity ID
        """
        # Convert tokens to continuous embeddings
        x = self.embedding(tokens)
        
        # Generate Speaker Identity Vector (The "Celebrity" factor)
        # This is injected into every Mamba block via the forward pass
        spk_emb = self.speaker_embedding(speaker_ids) 
        
        # Pass through Selective SSM layers
        # Recurrent dynamics capture long-range dependencies (L >> 10^4)
        for layer in self.layers:
            x = layer(x, spk_emb)
            
        x = self.norm_f(x)
        
        # Output logits for next-token prediction
        logits = self.lm_head(x)
        return logits

    def convert_voice(self, source_tokens, target_speaker_id):
        """
        Inference method for Voice Conversion.
        Replaces source identity with target celebrity identity.
        """
        self.eval()
        with torch.no_grad():
            # In a real conversion, you might use the Mamba state to 
            # 're-read' the source tokens but conditioned on the target ID.
            logits = self.forward(source_tokens, target_speaker_id)
            return torch.argmax(logits, dim=-1)