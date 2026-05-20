"""
Image Classifier — Gradio App
================================
Upload any photo and get top-5 ImageNet predictions with confidence bars.
Uses MobileNetV2 pretrained on ImageNet via torchvision.
"""

import gradio as gr
import torch
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import json, urllib.request

# ── Model + labels ─────────────────────────────────────────────────────────────

weights   = MobileNet_V2_Weights.IMAGENET1K_V2
model     = mobilenet_v2(weights=weights)
model.eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]

# ── Inference ──────────────────────────────────────────────────────────────────

def classify(image: Image.Image):
    if image is None:
        return {}
    tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    probs = torch.softmax(logits[0], dim=0)
    top5  = torch.topk(probs, 5)
    return {categories[i]: float(p) for i, p in zip(top5.indices, top5.values)}

# ── UI ────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Image Classifier") as demo:
    gr.Markdown("# Image Classifier")
    gr.Markdown(
        "Upload any photo and the model returns the **top-5 ImageNet predictions** "
        "with confidence scores. Powered by **MobileNetV2** pretrained on ImageNet-1K."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Image")
            classify_btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            label_output = gr.Label(num_top_classes=5, label="Predictions")

    gr.Examples(
        examples=[
            ["https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/320px-Cute_dog.jpg"],
        ],
        inputs=[image_input],
        label="Try an example",
    )

    classify_btn.click(fn=classify, inputs=[image_input], outputs=[label_output])
    image_input.change(fn=classify, inputs=[image_input], outputs=[label_output])

if __name__ == "__main__":
    demo.launch()
