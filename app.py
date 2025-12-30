import torch
import gradio as gr
# CHANGE: Import FlowMatchEulerDiscreteScheduler
from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel, FlowMatchEulerDiscreteScheduler
from transformers import BitsAndBytesConfig, AutoModelForVision2Seq
from PIL import Image
import gc

# 1. Configuration NF4 + BFloat16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16, 
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

print("Loading components...")
transformer = QwenImageTransformer2DModel.from_pretrained(
    "Qwen/Qwen-Image-Edit",
    subfolder="transformer",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

text_encoder = AutoModelForVision2Seq.from_pretrained(
    "Qwen/Qwen-Image-Edit",
    subfolder="text_encoder",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

print("Building pipeline...")
pipe = QwenImageEditPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit",
    transformer=transformer,
    text_encoder=text_encoder,
    torch_dtype=torch.bfloat16
)

# --- KEY FIX: FlowMatch Scheduler ---
print("Setting up FlowMatch Euler scheduler...")
# This scheduler supports the 'mu' parameter required by Qwen
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
# --------------------------------------------------

if torch.cuda.is_available():
    print("Memory optimization (CPU Offload)...")
    pipe.enable_model_cpu_offload() 
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

def edit_image(image, prompt, resolution_choice):
    if image is None: return None
    
    gc.collect()
    torch.cuda.empty_cache()
    
    # Resolution selection
    target_size = (1024, 1024)
    if resolution_choice == "HD (1280x720)":
        target_size = (1280, 720)
    elif resolution_choice == "Full HD (1920x1080)":
        target_size = (1920, 1080)
    
    image = image.convert("RGB").resize(target_size, Image.LANCZOS)
    
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = pipe(
                prompt=prompt, 
                negative_prompt="artifacts, lowres, noise, grainy, distorted",
                image=image, 
                # 30-40 steps is the sweet spot for NF4
                num_inference_steps=35, 
                # Reduce Guidance for cleaner images
                guidance_scale=3.5, 
                # true_cfg_scale should be kept slightly below guidance_scale
                true_cfg_scale=3.5,
                # Add generation for stability (optional)
                max_sequence_length=128 
            ).images[0]
            
    return result

res_radio = gr.Radio(
    ["Square (1024x1024)", "HD (1280x720)", "Full HD (1920x1080)"],
    label="Resolution",
    value="Square (1024x1024)"
)

demo = gr.Interface(
    fn=edit_image,
    inputs=[gr.Image(type="pil"), gr.Textbox(label="Prompt"), res_radio],
    outputs=gr.Image(type="pil"),
    title="Qwen Image Edit - Flow Matching Pro",
    description="Uses FlowMatchEulerDiscreteScheduler for maximum clarity."
)

demo.launch(server_name="0.0.0.0", server_port=7860)