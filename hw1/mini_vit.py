import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    """
    Splits the image into patches and embeds them linearly.
    """
    def __init__(self, in_channels=3, patch_size=16, embed_dim=256, img_size=224):
        super().__init__()
        self.patch_size = patch_size
        num_patches = (img_size // patch_size) ** 2
        
        # Using Conv2d is a standard way to implement non-overlapping patch embeddings
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # Class token and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

    def forward(self, x):
        B = x.shape[0]
        # x shape: (B, C, H, W) -> (B, embed_dim, H/patch_size, W/patch_size)
        x = self.proj(x)
        # Flatten the spatial dimensions: (B, embed_dim, num_patches) -> (B, num_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        
        # Expand cls_token to match batch size and concatenate
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Add positional embedding
        x = x + self.pos_embed
        return x

class Attention(nn.Module):
    """
    Multi-Head Self-Attention module.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        # qkv shape: (3, B, num_heads, N, head_dim)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores: (B, num_heads, N, N)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        # Weighted sum of values: (B, N, C)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class MLP(nn.Module):
    """
    Multi-Layer Perceptron used in Transformer blocks.
    """
    def __init__(self, in_features, hidden_features, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class TransformerBlock(nn.Module):
    """
    A single Transformer Encoder block.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        hidden_features = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=hidden_features)

    def forward(self, x):
        # Pre-norm formulation
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MiniViT(nn.Module):
    """
    Mini Vision Transformer architecture.
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000, 
                 embed_dim=256, depth=4, num_heads=8, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        # Patch extraction and embedding
        self.patch_embed = PatchEmbedding(in_channels, patch_size, embed_dim, img_size)
        
        # Transformer Encoder layers
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias)
            for _ in range(depth)
        ])
        
        # Final Norm and Classification Head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # 1. Patch Embedding & Position Embedding
        x = self.patch_embed(x)
        
        # 2. Pass through Transformer blocks
        for block in self.blocks:
            x = block(x)
            
        # 3. LayerNorm
        x = self.norm(x)
        
        # 4. Extract CLS token output for classification
        cls_token_final = x[:, 0]
        
        # 5. Classification head
        out = self.head(cls_token_final)
        return out

if __name__ == "__main__":
    print("Initializing Mini Vision Transformer (MiniViT)...")
    model = MiniViT(
        img_size=224, 
        patch_size=16, 
        in_channels=3, 
        num_classes=1000, 
        embed_dim=256,   # Smaller dimension for 'mini' version
        depth=4,         # At least 4 encoder layers as requested
        num_heads=8
    )
    
    # Create a dummy input tensor matching the required shape (1, 3, 224, 224)
    dummy_input = torch.randn(1, 3, 224, 224)
    print(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    
    # Verify the output shape
    expected_shape = (1, 1000)
    assert output.shape == expected_shape, f"Forward pass failed! Expected shape {expected_shape}, but got {output.shape}"
    print("Test passed! Output shape matches the expected (1, 1000).")
