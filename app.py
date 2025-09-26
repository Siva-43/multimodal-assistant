from PIL import Image
import torch
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cpu"  # use CPU for simplicity

MODEL_NAME = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(MODEL_NAME)
model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)

def answer_question(image: Image.Image, question: str):
    if image is None or not question:
        return "Upload an image and type a question."
    inputs = processor(images=image, text=question, return_tensors="pt").to(device)
    output_ids = model.generate(**inputs, max_length=16)
    return processor.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]

demo = gr.Interface(
    fn=answer_question,
    inputs=[gr.Image(type="pil"), gr.Textbox(label="Ask a question about the image")],
    outputs="text",
    title="🖼️ Image + Text Q&A Assistant"
)

if __name__ == "__main__":
    demo.launch(share=True)
