# Image Classifier

Upload any photo and get **top-5 ImageNet predictions** with confidence scores.

## Model
- **Architecture**: MobileNetV2
- **Weights**: ImageNet-1K V2 (torchvision pretrained)
- **Classes**: 1,000 ImageNet categories
- **Accuracy**: 72.2% top-1 on ImageNet val

## How It Works
1. Upload any photo (animals, objects, food, vehicles, etc.)
2. The image is preprocessed with standard ImageNet normalization
3. MobileNetV2 runs inference and returns softmax probabilities
4. Top-5 predictions shown with confidence bars

## Live Demo
[Try it on Hugging Face Spaces](https://huggingface.co/spaces/Dnshitobu/image-classifier)

## Run Locally
```bash
pip install -r requirements.txt
python app.py
```

---
Built by [Dnshitobu](https://github.com/Dnshitobu)
