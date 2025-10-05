from dataclasses import dataclass
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, theta: float = 10000.0):
    """
    Precompute the frequency tensors for rotary positional embeddings (RoPE).
    
    This function implements the RoPE (Rotary Position Embedding) frequency computation from the paper
    "RoFormer: Enhanced Transformer with Rotary Position Embedding".
    
    Args:
        head_dim: Dimension of each attention head
        seq_len: Maximum sequence length
        device: Device to create tensors on ('cpu' or 'cuda')
        theta: Base value for frequency computation (default: 10000.0)
    
    Returns:
        Complex tensor of shape (seq_len, head_dim/2) containing frequency pairs
    """
    
    # RoPE requires the embedding dimension to be even to form frequency pairs
    assert head_dim % 2 == 0, "Dimension must be divisible by 2 for RoPE computation"

    # Step 1: Create a sequence of even numbers [0, 2, 4, ..., head_dim-2]
    # These will be used in computing frequency bands for different dimensions
    theta_numerator = torch.arange(0, head_dim, 2).float()
    
    # Step 2: Compute frequency bands
    # For each dimension i, compute theta_i = 1 / (theta^(2i/dim))
    # This creates frequency bands that scale exponentially
    # Shape: (head_dim/2,)
    theta_denominator = theta ** (theta_numerator / head_dim)
    frequency_bands = 1.0 / theta_denominator.to(device)
    
    # Step 3: Create position indices [0, 1, 2, ..., seq_len-1]
    # These represent each position in the sequence
    # Shape: (seq_len,)
    positions = torch.arange(seq_len, device=device)
    
    # Step 4: Compute the outer product of positions and frequency bands
    # This creates a matrix where each row represents a position,
    # and each column represents the position scaled by a frequency band
    # Shape: (seq_len, head_dim/2)
    freqs = torch.outer(positions, frequency_bands).float()
    
    # Step 5: Convert to complex numbers in polar form
    # For each position m and frequency band theta_i, compute:
    # c = R * exp(m * theta_i), where R = 1
    # This will be used to rotate the embeddings in the attention mechanism
    # Shape: (seq_len, head_dim/2)
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    
    return freqs_complex

def apply_rotary_embeddings(x: torch.Tensor, freqs_complex: torch.Tensor, device: str):
    """
    Applies rotary position embeddings to the input tensor.
    
    This function implements the core rotation operation from the RoPE (Rotary Position Embedding) paper.
    It takes a tensor of embeddings and rotates them based on their position in the sequence.
    
    The rotation is done using complex numbers, where each pair of dimensions in the embedding
    is treated as a complex number (real and imaginary parts). The rotation preserves the relative
    positions of tokens while adding position information.
    
    Args:
        x: Input tensor of shape (batch_size, seq_len, n_heads, head_dim)
           Contains the query/key/value embeddings that need position information
        freqs_complex: Precomputed frequency tensor of shape (seq_len, head_dim/2)
                      Contains the complex numbers used for rotation
        device: Device to place tensors on ('cpu' or 'cuda')
    
    Returns:
        Tensor of same shape as input, with rotary position embeddings applied
    """
    
    # Step 1: Convert input tensor to complex numbers
    # The input tensor has shape (batch_size, seq_len, n_heads, head_dim)
    # We reshape it to treat consecutive pairs of dimensions as complex numbers
    # For example, if head_dim=4, we treat [a,b,c,d] as [a+bi, c+di]
    # Shape: (batch_size, seq_len, n_heads, head_dim) -> (batch_size, seq_len, n_heads, head_dim/2)
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    
    # Step 2: Prepare frequency tensor for broadcasting
    # The frequency tensor needs to match the shape of x_complex
    # We add dimensions for batch and heads so it can be broadcast across them
    # Shape: (seq_len, head_dim/2) -> (1, seq_len, 1, head_dim/2)
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
    
    # Step 3: Apply rotation using complex multiplication
    # Multiplying two complex numbers (a+bi) * (c+di) = (ac-bd) + (ad+bc)i
    # This effectively rotates the original embedding by an angle determined by the position
    # Shape: (batch_size, seq_len, n_heads, head_dim/2)
    x_rotated = x_complex * freqs_complex
    
    # Step 4: Convert back to real numbers
    # We need to convert the complex numbers back to pairs of real numbers
    # Shape: (batch_size, seq_len, n_heads, head_dim/2) -> (batch_size, seq_len, n_heads, head_dim/2, 2)
    x_out = torch.view_as_real(x_rotated)
    
    # Step 5: Reshape back to original dimensions
    # Flatten the last two dimensions back into one
    # Shape: (batch_size, seq_len, n_heads, head_dim/2, 2) -> (batch_size, seq_len, n_heads, head_dim)
    x_out = x_out.reshape(*x.shape)
    
    # Ensure output is on the correct device and has the same type as input
    return x_out.type_as(x).to(device)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        # (B, Seq_Len, N_KV_Heads, 1, Head_Dim)
        x[:, :, :, None, :]
        # (B, Seq_Len, N_KV_Heads, N_Rep, Head_Dim)
        .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
        # (B, Seq_Len, N_KV_Heads * N_Rep, Head_Dim)
        .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
    )


@dataclass
class ModelArgs:
    """
    Configuration class for the Transformer model hyperparameters.
    Using Python's dataclass for clean initialization and representation.
    
    This implements a configuration similar to the Llama 2 architecture.
    """
    
    # Core architecture parameters
    dim: int = 4096  
    """Size of the embedding vectors and hidden layers throughout the model"""
    
    n_layers: int = 32
    """Number of transformer blocks/layers in the model"""
    
    n_heads: int = 32
    """Number of attention heads for queries in each transformer block"""
    
    n_kv_heads: Optional[int] = None
    """
    Number of attention heads for keys and values (for grouped-query attention).
    If None, will use the same number as n_heads (standard multi-head attention).
    Allows for memory-efficient attention by using fewer key/value heads than query heads.
    """
    
    vocab_size: int = -1
    """Size of the token vocabulary. Must be set based on the tokenizer being used."""
    
    multiple_of: int = 256
    """
    Forces the hidden layer dimensions to be multiples of this value.
    Helps with performance optimization on modern hardware.
    """
    
    ffn_dim_multiplier: Optional[float] = None
    """
    Optional multiplier for the feed-forward network dimension.
    Can be used to make the FFN layer wider than the standard 4x expansion.
    """
    
    norm_eps: float = 1e-5
    """Small constant added to normalization layers to prevent division by zero"""
    
    # Generation/Inference parameters
    max_batch_size: int = 32
    """Maximum batch size for efficient key/value caching during text generation"""
    
    max_seq_len: int = 2048
    """Maximum sequence length the model can process"""
    
    device: str = None
    """Device to place the model on ('cuda' or 'cpu')"""


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) # the gamma parameter
        
    def _norm(self, x: torch.Tensor):
        # (B, Seq_Len, Dim) * (B, Seq_Len, 1) = (B, Seq_Len, Dim)
        # rsqrt: 1 / sqrt(x)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        
    def forward(self, x: torch.Tensor):
        # (Dim) * (B, Seq_Len, Dim) = (B, Seq_Len, Dim)
        return self.weight * self._norm(x.float()).type_as(x)


class SelfAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        # Indicates the number of heads for the Keys and Values
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # Indicates the number of heads for the Queries
        self.n_heads_q = args.n_heads
        # Indicates how many times the Keys and Values should be repeated
        self.n_rep = self.n_heads_q // self.n_kv_heads
        # Indicates the dimension of each head, that is, the part of the embedding that each head will be responsible for
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.cache_k = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim))
        self.cache_v = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_complex: torch.Tensor
    ):
        batch_size, seq_len, _ = x.shape  # (B, 1, Dim)

        # (B, 1, Dim) -> (B, 1, H_Q * Head_Dim)
        xq = self.wq(x)
        # (B, 1, Dim) -> (B, 1, H_KV * Head_Dim)
        xk = self.wk(x)
        # (B, 1, Dim) -> (B, 1, H_KV * Head_Dim)
        xv = self.wv(x)

        # (B, 1, H_Q * Head_Dim) -> (B, 1, H_Q, Head_Dim)
        xq = xq.view(batch_size, seq_len, self.n_heads_q, self.head_dim)
        # (B, 1, H_KV * Head_Dim) -> (B, 1, H_KV, Head_Dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        # (B, 1, H_KV * Head_Dim) -> (B, 1, H_KV, Head_Dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # (B, 1, H_Q, Head_Dim) --> (B, 1, H_Q, Head_Dim)
        xq = apply_rotary_embeddings(xq, freqs_complex, device=x.device)
        # (B, 1, H_KV, Head_Dim) --> (B, 1, H_KV, Head_Dim)
        xk = apply_rotary_embeddings(xk, freqs_complex, device=x.device)

        # Replace the entry in the cache
        self.cache_k[:batch_size, start_pos : start_pos + seq_len] = xk
        self.cache_v[:batch_size, start_pos : start_pos + seq_len] = xv

        # (B, Seq_Len_KV, H_KV, Head_Dim)
        keys = self.cache_k[:batch_size, : start_pos + seq_len]
        # (B, Seq_Len_KV, H_KV, Head_Dim)
        values = self.cache_v[:batch_size, : start_pos + seq_len]

        # Since every group of Q shares the same K and V heads, just repeat the K and V heads for every Q in the same group.

        # (B, Seq_Len_KV, H_KV, Head_Dim) --> (B, Seq_Len_KV, H_Q, Head_Dim)
        keys = repeat_kv(keys, self.n_rep)
        # (B, Seq_Len_KV, H_KV, Head_Dim) --> (B, Seq_Len_KV, H_Q, Head_Dim)
        values = repeat_kv(values, self.n_rep)

        # (B, 1, H_Q, Head_Dim) -> (B, H_Q, 1, Head_Dim)
        xq = xq.transpose(1, 2)
        # (B, Seq_Len_KV, H_Q, Head_Dim) -> (B, H_Q, Seq_Len_KV, Head_Dim)
        keys = keys.transpose(1, 2)
        # (B, Seq_Len_KV, H_Q, Head_Dim) -> (B, H_Q, Seq_Len_KV, Head_Dim)
        values = values.transpose(1, 2)

        # (B, H_Q, 1, Head_Dim) @ (B, H_Q, Head_Dim, Seq_Len_KV) -> (B, H_Q, 1, Seq_Len_KV)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        # (B, H_Q, 1, Seq_Len_KV) -> (B, H_Q, 1, Seq_Len_KV)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)

        # (B, H_Q, 1, Seq_Len) @ (B, H_Q, Seq_Len_KV, Head_Dim) -> (B, H_Q, 1, Head_Dim)
        output = torch.matmul(scores, values)
        # (B, H_Q, 1, Head_Dim) -> (B, 1, H_Q, Head_Dim) -> (B, 1, Dim)
        output = (output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1))
        return self.wo(output) # (B, 1, Dim) -> (B, 1, Dim)

class FeedForward(nn.Module):
    def __init__(
        self,
        args: ModelArgs
    ):
        super().__init__()

        hidden_dim = 4 * args.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)
        # Round the hidden_dim to the nearest multiple of the multiple_of parameter
        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)

        self.w1 = nn.Linear(args.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias=False)
        self.w3 = nn.Linear(args.dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor):
        # (B, Seq_Len, Dim) --> (B, Seq_Len, Hidden_Dim)
        swish = F.silu(self.w1(x))
        # (B, Seq_Len, Dim) --> (B, Seq_Len, Hidden_Dim)
        x_V = self.w3(x)
        # (B, Seq_Len, Hidden_Dim) * (B, Seq_Len, Hidden_Dim) --> (B, Seq_Len, Hidden_Dim)
        x = swish * x_V
        # (B, Seq_Len, Hidden_Dim) --> (B, Seq_Len, Dim)
        x = self.w2(x)
        return x
  
class EncoderBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads

        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)

        # Normalization BEFORE the attention block
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # Normalization BEFORE the feed forward block
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        
    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        # (B, Seq_Len, Dim) + (B, Seq_Len, Dim) --> (B, Seq_Len, Dim)
        h = x + self.attention.forward(
            self.attention_norm(x), start_pos, freqs_complex
        )
        # (B, Seq_Len, Dim) + (B, Seq_Len, Dim) --> (B, Seq_Len, Dim)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out        
           

class Transformer(nn.Module):
    """
    Main transformer model implementing the Llama 2 architecture.
    This is an auto-regressive transformer using rotary positional embeddings.
    """
    
    def __init__(self, args: ModelArgs):
        """
        Initialize the transformer model.
        
        Args:
            args: ModelArgs configuration object containing all model hyperparameters
        """
        super().__init__()
        
        # Ensure the vocabulary size has been properly set
        assert args.vocab_size != -1, "Vocab size must be set before model initialization"
        
        # Store configuration
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        
        # Token embedding layer: converts token IDs to vectors of size 'dim'
        self.tok_embeddings = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=args.dim
        )
        
        # Stack of transformer encoder blocks
        self.layers = nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(EncoderBlock(args))
            
        # Final normalization layer
        self.norm = nn.LayerNorm(args.dim, eps=args.norm_eps)
        
        # Output projection to vocabulary size (for next-token prediction)
        self.output = nn.Linear(
            in_features=args.dim,
            out_features=self.vocab_size,
            bias=False
        )
        
        # Precompute rotary position embedding frequencies
        # We compute for 2x max_seq_len to handle potential cached KV attention
        self.freq_complex = precompute_theta_pos_frequencies(
            head_dim=self.args.dim // self.args.n_heads,
            seq_len=self.args.max_seq_len * 2,
            device=self.args.device
        )
        
    def forward(self, tokens: torch.Tensor, start_pos: int):
        """
        Forward pass through the transformer model.
        
        Args:
            tokens: Tensor of token IDs of shape (batch_size, seq_len)
            start_pos: Starting position in the sequence (used for positional embeddings)
            
        Returns:
            Logits for next-token prediction of shape (batch_size, seq_len, vocab_size)
        """
        # Get batch size and sequence length from input
        batch_size, seq_len = tokens.shape
        
        # Convert token IDs to embeddings
        # Shape: (batch_size, seq_len, dim)
        h = self.tok_embeddings(tokens)
        
        # Get the position-specific frequency pairs for this sequence
        # These are used by the rotary position embeddings in the attention layers
        freqs_complex = self.freq_complex[start_pos:start_pos + seq_len]
        
        # Apply each transformer layer in sequence
        for layer in self.layers:
            h = layer(h, start_pos, freqs_complex)
            
        # Apply final normalization
        h = self.norm(h)
        
        # Project to vocabulary size and convert to float32 for stability
        output = self.output(h).float()
        
        return output
        