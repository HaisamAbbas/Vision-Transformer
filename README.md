# Vision Transformer

A compact, educational PyTorch implementation of Vision Transformer (ViT) for image classification.

## Project Structure

- **model.py** - Core ViT implementation with patch embedding, transformer blocks, and classification head
- **train.py** - Training script with CLI arguments for flexible configuration
- **utils.py** - Helper functions for accuracy computation and checkpoint management
- **submit.sh** - Submission script for job schedulers
- **VisionTransformer.ipynb** - Jupyter notebook demonstrating model usage and forward pass
- **vit-env/** - Python virtual environment

## Installation

Create and activate the virtual environment:

```bash
python -m venv vit-env
.\vit-env\Scripts\Activate.ps1  # On Windows
source vit-env/bin/activate     # On Linux/Mac
```

Install dependencies:

```bash
pip install torch torchvision matplotlib pandas tqdm
```

## Usage

### Quick Test

Run a forward pass to verify the model:

```bash
python -c "from model import VisionTransformer; import torch; m=VisionTransformer(img_size=224, patch_size=16, num_classes=10); x=torch.randn(1,3,224,224); y=m(x); print(y.shape)"
```

### Training

Train on CIFAR-10:

```bash
python train.py --epochs 10 --batch-size 32 --lr 1e-3 --img-size 224
```

Options:
- `--epochs` - Number of training epochs (default: 1)
- `--batch-size` - Batch size (default: 32)
- `--lr` - Learning rate (default: 1e-3)
- `--img-size` - Image size (default: 224)
- `--num-classes` - Number of classes (default: 10)
- `--device` - Device to use (default: cuda if available, else cpu)
- `--save` - Checkpoint save path (default: checkpoints/checkpoint.pth.tar)

### Jupyter Notebook

Launch the notebook to explore the model:

```bash
jupyter notebook VisionTransformer.ipynb
```

## Model Architecture

The Vision Transformer consists of:

1. **Patch Embedding** - Splits image into patches and projects to embedding dimension
2. **Positional Encoding** - Adds learnable positional embeddings
3. **Transformer Blocks** - Multi-head attention + MLP blocks with residual connections
4. **Classification Head** - Linear layer for final predictions

## References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
