import os

import gradio as gr
from gradio_imageslider import ImageSlider
import argparse
import ast
import functools
import random
from SUPIR.util import HWC3, upscale_image, fix_resize, convert_dtype
import numpy as np
import torch
from SUPIR.util import create_SUPIR_model, load_ckpt_by_sign
from SUPIR.utils.devices import torch_gc
from SUPIR.utils.history import prune_history
from PIL import Image
from llava.llava_agent import LLavaAgent
from CKPT_PTH import LLAVA_MODEL_PATH
import einops
import copy
import time
from fastapi import FastAPI
from pydantic import BaseModel

FastAPI.model_config = {"arbitrary_types_allowed": True}


parser = argparse.ArgumentParser()
parser.add_argument("--opt", type=str, default='options/SUPIR_v0.yaml')
parser.add_argument("--ip", type=str, default='127.0.0.1')
parser.add_argument("--port", type=int, default='6688')
parser.add_argument("--no_llava", action='store_true', default=False)
parser.add_argument("--use_image_slider", action='store_true', default=False)
parser.add_argument("--log_history", action='store_true', default=False)
parser.add_argument("--loading_half_params", action='store_true', default=False)
parser.add_argument("--use_tile_vae", action='store_true', default=False)
parser.add_argument("--encoder_tile_size", type=int, default=512)
parser.add_argument("--decoder_tile_size", type=int, default=64)
parser.add_argument("--load_8bit_llava", action='store_true', default=False)
args = parser.parse_args()
server_ip = args.ip
server_port = args.port
use_llava = not args.no_llava

if torch.cuda.device_count() >= 2:
    SUPIR_device = 'cuda:0'
    LLaVA_device = 'cuda:1'
elif torch.cuda.device_count() == 1:
    SUPIR_device = 'cuda:0'
    LLaVA_device = 'cuda:0'
else:
    raise ValueError('Currently support CUDA only.')

# load SUPIR
model, default_setting = create_SUPIR_model(args.opt, SUPIR_sign='Q', load_default_setting=True)
if args.loading_half_params:
    model = model.half()
if args.use_tile_vae:
    model.init_tile_vae(encoder_tile_size=args.encoder_tile_size, decoder_tile_size=args.decoder_tile_size)
model = model.to(SUPIR_device)
model.first_stage_model.denoise_encoder_s1 = copy.deepcopy(model.first_stage_model.denoise_encoder)
model.current_model = 'v0-Q'
CACHE_CKPT = os.environ.get('SUPIR_CACHE_CKPT', '0') == '1'
LLAVA_UNLOAD = os.environ.get('SUPIR_LLAVA_UNLOAD', '0') == '1'
_ckpt_cache = {}


def get_ckpt(sign):
    if sign in _ckpt_cache:
        return _ckpt_cache[sign]
    ckpt = load_ckpt_by_sign(args.opt, sign)
    if CACHE_CKPT:
        _ckpt_cache[sign] = ckpt
    return ckpt

# load LLaVA
llava_agent = None


def get_llava_agent():
    global llava_agent
    if llava_agent is None:
        llava_agent = LLavaAgent(LLAVA_MODEL_PATH, device=LLaVA_device, load_8bit=args.load_8bit_llava,
                                 load_4bit=False)
    return llava_agent


if use_llava and not LLAVA_UNLOAD:
    get_llava_agent()

MAX_PIXELS = int(float(os.environ.get('SUPIR_MAX_MEGAPIXELS', '0')) * 1_000_000)
HISTORY_DIR = os.environ.get('SUPIR_HISTORY_DIR', './history')
HISTORY_MAX = int(os.environ.get('SUPIR_HISTORY_MAX', '200'))
OOM_HINT = ('Your graphics card ran out of memory. Try a smaller photo, choose "Keep the same size", '
            'or close other programs that use the graphics card, then try again.')


def require_image(image, message):
    if image is None:
        raise gr.Error(message)


def friendly_oom(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except torch.cuda.OutOfMemoryError:
            torch_gc()
            raise gr.Error(OOM_HINT)
    return wrapper



@friendly_oom
def stage1_process(input_image, gamma_correction):
    require_image(input_image, 'Please upload an input image first.')
    torch.cuda.set_device(SUPIR_device)
    LQ = HWC3(input_image)
    LQ = fix_resize(LQ, 512)
    # stage1
    LQ = np.array(LQ) / 255 * 2 - 1
    LQ = torch.tensor(LQ, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(SUPIR_device)[:, :3, :, :]
    LQ = model.batchify_denoise(LQ, is_stage1=True)
    LQ = (LQ[0].permute(1, 2, 0) * 127.5 + 127.5).cpu().numpy().round().clip(0, 255).astype(np.uint8)
    # gamma correction
    LQ = LQ / 255.0
    LQ = np.power(LQ, gamma_correction)
    LQ *= 255.0
    LQ = LQ.round().clip(0, 255).astype(np.uint8)
    return LQ

@friendly_oom
def llave_process(input_image, temperature, top_p, qs=None):
    require_image(input_image, 'Run Stage 1 first so there is an image to caption.')
    torch.cuda.set_device(LLaVA_device)
    if use_llava:
        LQ = HWC3(input_image)
        LQ = Image.fromarray(LQ.astype('uint8'))
        global llava_agent
        captions = get_llava_agent().gen_image_caption([LQ], temperature=temperature, top_p=top_p, qs=qs)
        if LLAVA_UNLOAD:
            llava_agent = None
            torch_gc()
    else:
        captions = ['LLaVA is not available. Please add text manually.']
    return captions[0]

def auto_caption(denoise_image, prompt, temperature, top_p, qs):
    if prompt and prompt.strip():
        return prompt
    return llave_process(denoise_image, temperature, top_p, qs)


@friendly_oom
def stage2_process(input_image, prompt, a_prompt, n_prompt, num_samples, upscale, edm_steps, s_stage1, s_stage2,
                   s_cfg, seed, s_churn, s_noise, color_fix_type, diff_dtype, ae_dtype, gamma_correction,
                   linear_CFG, linear_s_stage2, spt_linear_CFG, spt_linear_s_stage2, model_select):
    require_image(input_image, 'Please upload an input image first.')
    torch.cuda.set_device(SUPIR_device)
    start_time = time.time()
    seed = int(seed) if seed is not None else -1
    if seed < 0:
        seed = random.randint(0, 2 ** 31 - 1)
    event_id = str(time.time_ns())
    event_dict = {'event_id': event_id, 'localtime': time.ctime(), 'prompt': prompt, 'a_prompt': a_prompt,
                  'n_prompt': n_prompt, 'num_samples': num_samples, 'upscale': upscale, 'edm_steps': edm_steps,
                  's_stage1': s_stage1, 's_stage2': s_stage2, 's_cfg': s_cfg, 'seed': seed, 's_churn': s_churn,
                  's_noise': s_noise, 'color_fix_type': color_fix_type, 'diff_dtype': diff_dtype, 'ae_dtype': ae_dtype,
                  'gamma_correction': gamma_correction, 'linear_CFG': linear_CFG, 'linear_s_stage2': linear_s_stage2,
                  'spt_linear_CFG': spt_linear_CFG, 'spt_linear_s_stage2': spt_linear_s_stage2,
                  'model_select': model_select}

    if model_select != model.current_model:
        if model_select == 'v0-Q':
            print('load v0-Q')
            model.load_state_dict(get_ckpt('Q'), strict=False)
            model.current_model = 'v0-Q'
        elif model_select == 'v0-F':
            print('load v0-F')
            model.load_state_dict(get_ckpt('F'), strict=False)
            model.current_model = 'v0-F'
    input_image = HWC3(input_image)
    input_image = upscale_image(input_image, upscale, unit_resolution=32,
                                min_size=1024)
    if MAX_PIXELS and input_image.shape[0] * input_image.shape[1] > MAX_PIXELS:
        raise gr.Error(f'The output would be {input_image.shape[1]}x{input_image.shape[0]} pixels, above the '
                       f'limit of {MAX_PIXELS / 1e6:.0f} megapixels (SUPIR_MAX_MEGAPIXELS). '
                       'Use a smaller image or a lower Upscale value.')

    LQ = np.array(input_image) / 255.0
    LQ = np.power(LQ, gamma_correction)
    LQ *= 255.0
    LQ = LQ.round().clip(0, 255).astype(np.uint8)
    LQ = LQ / 255 * 2 - 1
    LQ = torch.tensor(LQ, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(SUPIR_device)[:, :3, :, :]
    if use_llava:
        captions = [prompt]
    else:
        captions = ['']

    model.ae_dtype = convert_dtype(ae_dtype)
    model.model.dtype = convert_dtype(diff_dtype)

    samples = model.batchify_sample(LQ, captions, num_steps=edm_steps, restoration_scale=s_stage1, s_churn=s_churn,
                                    s_noise=s_noise, cfg_scale=s_cfg, control_scale=s_stage2, seed=seed,
                                    num_samples=num_samples, p_p=a_prompt, n_p=n_prompt, color_fix_type=color_fix_type,
                                    use_linear_CFG=linear_CFG, use_linear_control_scale=linear_s_stage2,
                                    cfg_scale_start=spt_linear_CFG, control_scale_start=spt_linear_s_stage2)

    x_samples = (einops.rearrange(samples, 'b c h w -> b h w c') * 127.5 + 127.5).cpu().numpy().round().clip(
        0, 255).astype(np.uint8)
    results = [x_samples[i] for i in range(num_samples)]
    del samples, LQ
    torch_gc()

    if args.log_history:
        run_dir = os.path.join(HISTORY_DIR, event_id[:5], event_id[5:])
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, 'logs.txt'), 'w') as f:
            f.write(str(event_dict))
        Image.fromarray(input_image).save(os.path.join(run_dir, 'LQ.png'))
        for i, result in enumerate(results):
            Image.fromarray(result).save(os.path.join(run_dir, f'HQ_{i}.png'))
        prune_history(HISTORY_DIR, HISTORY_MAX)
    height, width = results[0].shape[:2]
    summary = (f'Done in {time.time() - start_time:.1f}s | output {width}x{height} | seed {seed} | '
               f'{model_select} | {edm_steps} steps')
    return [input_image] + results, event_id, 3, '', summary


def load_and_reset(param_setting):
    edm_steps = default_setting.edm_steps
    s_stage2 = 1.0
    s_stage1 = -1.0
    s_churn = 5
    s_noise = 1.003
    a_prompt = 'Cinematic, High Contrast, highly detailed, taken using a Canon EOS R camera, hyper detailed photo - ' \
               'realistic maximum detail, 32k, Color Grading, ultra HD, extreme meticulous detailing, skin pore ' \
               'detailing, hyper sharpness, perfect without deformations.'
    n_prompt = 'painting, oil painting, illustration, drawing, art, sketch, oil painting, cartoon, CG Style, ' \
               '3D render, unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, ' \
               'signature, jpeg artifacts, deformed, lowres, over-smooth'
    color_fix_type = 'Wavelet'
    spt_linear_s_stage2 = 0.0
    linear_s_stage2 = False
    linear_CFG = True
    if param_setting == "Quality":
        s_cfg = default_setting.s_cfg_Quality
        spt_linear_CFG = default_setting.spt_linear_CFG_Quality
    elif param_setting == "Fidelity":
        s_cfg = default_setting.s_cfg_Fidelity
        spt_linear_CFG = default_setting.spt_linear_CFG_Fidelity
    else:
        raise NotImplementedError
    return edm_steps, s_cfg, s_stage2, s_stage1, s_churn, s_noise, a_prompt, n_prompt, color_fix_type, linear_CFG, \
        linear_s_stage2, spt_linear_CFG, spt_linear_s_stage2


def apply_preset(param_setting):
    model_choice = 'v0-F' if param_setting == 'Fidelity' else 'v0-Q'
    return load_and_reset(param_setting) + (model_choice,)


STYLE_CHOICES = {'Natural look (recommended)': 'Quality', 'Stay closer to my original': 'Fidelity'}
SIZE_CHOICES = {'Keep the same size': 1, '2x bigger': 2, '4x bigger': 4}
SIMPLE_MAX_SIDE = int(os.environ.get('SUPIR_SIMPLE_MAX_SIDE', '4096'))
DEFAULT_QS = ('Describe this image and its style in a very detailed manner. '
              'The image is a realistic photography, not an art painting.')


def simple_enhance(input_image, style, size, auto_describe, description, progress=gr.Progress()):
    require_image(input_image, 'Please add a photo first.')
    start = time.time()
    preset = STYLE_CHOICES.get(style, 'Quality')
    scale = SIZE_CHOICES.get(size, 1)
    longest = max(input_image.shape[:2])
    if scale > 1 and longest * scale > SIMPLE_MAX_SIDE:
        scale = max(1, SIMPLE_MAX_SIDE // longest)
        gr.Info('Your photo is large, so it was enlarged less than you chose to stay within memory.')
    progress(0.05, desc='Getting your photo ready')
    (edm_steps, s_cfg, s_stage2, s_stage1, s_churn, s_noise, a_prompt, n_prompt, color_fix_type, linear_CFG,
     linear_s_stage2, spt_linear_CFG, spt_linear_s_stage2) = load_and_reset(preset)
    model_choice = 'v0-F' if preset == 'Fidelity' else 'v0-Q'
    text = (description or '').strip()
    if not text and auto_describe and use_llava:
        progress(0.1, desc='Looking at your photo')
        text = llave_process(stage1_process(input_image, 1.0), 0.2, 0.7, DEFAULT_QS)
    progress(0.3, desc='Enhancing your photo. This can take a few minutes, please keep this page open')
    gallery, _, _, _, _ = stage2_process(
        input_image, text, a_prompt, n_prompt, 1, scale, edm_steps, s_stage1, s_stage2, s_cfg, -1, s_churn,
        s_noise, color_fix_type, 'fp16', 'bf16', 1.0, linear_CFG, linear_s_stage2, spt_linear_CFG,
        spt_linear_s_stage2, model_choice)
    height, width = gallery[-1].shape[:2]
    minutes, seconds = divmod(int(time.time() - start), 60)
    took = f'{minutes} min {seconds} s' if minutes else f'{seconds} s'
    message = (f'**Done in {took}.** Your photo is now {width} x {height} pixels. '
               'Use the download button on the image to save it.')
    return gallery, message


def submit_feedback(event_id, fb_score, fb_text):
    if args.log_history:
        if not event_id:
            return 'Run an image first, then submit feedback for that result.'
        log_path = os.path.join(HISTORY_DIR, event_id[:5], event_id[5:], 'logs.txt')
        if not os.path.exists(log_path):
            return 'No saved record was found for this result, feedback was not stored.'
        with open(log_path, 'r') as f:
            event_dict = ast.literal_eval(f.read())
        event_dict['feedback'] = {'score': fb_score, 'text': fb_text}
        with open(log_path, 'w') as f:
            f.write(str(event_dict))
        return 'Submit successfully, thank you for your comments!'
    else:
        return 'Submit failed, the server is not set to log history.'


simple_md = """
# Photo Restorer

Make old, blurry or small photos sharper and bigger. Add a photo, pick the options, then press the button.
"""

help_md = """
- **How long does it take?** Usually 1 to 5 minutes per photo, longer for bigger sizes. The first photo after
  starting the app is slowest.
- **Best results:** photos of people, places and objects. Keep this page open while it works.
- **Result looks too smooth or different?** Choose "Stay closer to my original".
- **Result not sharp enough?** Choose "Natural look" and add a short description of the photo.
- **Got an error about memory?** Try a smaller photo or "Keep the same size".
- Need full control? Open the **Advanced** tab.
"""

title_md = """
# **SUPIR: Practicing Model Scaling for Photo-Realistic Image Restoration**

⚠️SUPIR is still a research project under tested and is not yet a stable commercial product.

[[Paper](https://arxiv.org/abs/2401.13627)] &emsp; [[Project Page](http://supir.xpixel.group/)] &emsp; [[How to play](https://github.com/Fanghua-Yu/SUPIR/blob/master/assets/DemoGuide.png)]
"""


claim_md = """
## **Terms of use**

By using this service, users are required to agree to the following terms: The service is a research preview intended for non-commercial use only. It only provides limited safety measures and may generate offensive content. It must not be used for any illegal, harmful, violent, racist, or sexual purposes. The service may collect user dialogue data for future research. Please submit a feedback to us if you get any inappropriate answer! We will collect those to keep improving our models. For an optimal experience, please use desktop computers for this demo, as mobile devices may compromise its quality.

## **License**

The service is a research preview intended for non-commercial use only, subject to the model [License](https://github.com/Fanghua-Yu/SUPIR) of SUPIR.
"""


auth_env = os.environ.get('SUPIR_AUTH', '')
auth = tuple(auth_env.split(':', 1)) if ':' in auth_env else None

block = gr.Blocks(title='Photo Restorer (SUPIR)').queue(
    max_size=int(os.environ.get('SUPIR_QUEUE_MAX', '8')),
    default_concurrency_limit=1,
)
with block:
    with gr.Tabs():
        with gr.Tab("Simple"):
            gr.Markdown(simple_md)
            with gr.Row():
                with gr.Column():
                    simple_input = gr.Image(type="numpy", label="1. Add your photo", height=380)
                    simple_style = gr.Radio(list(STYLE_CHOICES), value=list(STYLE_CHOICES)[0],
                                            label="2. How should it look?",
                                            info="Not happy with the result? Try the other option.")
                    simple_size = gr.Radio(list(SIZE_CHOICES), value='2x bigger', label="3. How big should it be?",
                                           info="Bigger photos take longer. Very large photos are enlarged less "
                                                "automatically.")
                    simple_describe = gr.Checkbox(label="Let the app describe my photo (better results, a little "
                                                        "slower)", value=use_llava, visible=use_llava)
                    simple_text = gr.Textbox(label="Describe your photo (optional)",
                                             placeholder="For example: an old black and white family portrait",
                                             info="A short description helps the app understand what it is "
                                                  "looking at.")
                    simple_button = gr.Button(value="Enhance my photo", variant="primary", size="lg")
                with gr.Column():
                    if args.use_image_slider:
                        simple_output = ImageSlider(label="Before and after", show_label=False)
                    else:
                        simple_output = gr.Gallery(label="Result", show_label=False)
                    simple_status = gr.Markdown("Your enhanced photo will appear here.")
                    with gr.Accordion("Tips and help", open=False):
                        gr.Markdown(help_md)
        with gr.Tab("Advanced"):
            with gr.Row():
                gr.Markdown(title_md)
            with gr.Row():
                with gr.Column():
                    with gr.Row(equal_height=True):
                        with gr.Column():
                            gr.Markdown("<center>Input</center>")
                            input_image = gr.Image(type="numpy", elem_id="image-input", height=400, width=400)
                        with gr.Column():
                            gr.Markdown("<center>Stage1 Output</center>")
                            denoise_image = gr.Image(type="numpy", elem_id="image-s1", height=400, width=400)
                    prompt = gr.Textbox(label="Prompt", value="")
                    with gr.Accordion("Stage1 options", open=False):
                        gamma_correction = gr.Slider(label="Gamma Correction", minimum=0.1, maximum=2.0, value=1.0, step=0.1)
                    with gr.Accordion("LLaVA options", open=False):
                        temperature = gr.Slider(label="Temperature", minimum=0., maximum=1.0, value=0.2, step=0.1)
                        top_p = gr.Slider(label="Top P", minimum=0., maximum=1.0, value=0.7, step=0.1)
                        qs = gr.Textbox(label="Question", value="Describe this image and its style in a very detailed manner. "
                                                                "The image is a realistic photography, not an art painting.")
                    with gr.Accordion("Stage2 options", open=False):
                        num_samples = gr.Slider(label="Num Samples", minimum=1, maximum=4, value=1, step=1,
                                                visible=not args.use_image_slider)
                        upscale = gr.Slider(label="Upscale", minimum=1, maximum=8, value=1, step=1)
                        edm_steps = gr.Slider(label="Steps", minimum=1, maximum=200, value=default_setting.edm_steps, step=1)
                        s_cfg = gr.Slider(label="Text Guidance Scale", minimum=1.0, maximum=15.0,
                                          value=default_setting.s_cfg_Quality, step=0.1)
                        s_stage2 = gr.Slider(label="Stage2 Guidance Strength", minimum=0., maximum=1., value=1., step=0.05)
                        s_stage1 = gr.Slider(label="Stage1 Guidance Strength", minimum=-1.0, maximum=6.0, value=-1.0, step=1.0)
                        seed = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, randomize=True)
                        s_churn = gr.Slider(label="S-Churn", minimum=0, maximum=40, value=5, step=1)
                        s_noise = gr.Slider(label="S-Noise", minimum=1.0, maximum=1.1, value=1.003, step=0.001)
                        a_prompt = gr.Textbox(label="Default Positive Prompt",
                                              value='Cinematic, High Contrast, highly detailed, taken using a Canon EOS R '
                                                    'camera, hyper detailed photo - realistic maximum detail, 32k, Color '
                                                    'Grading, ultra HD, extreme meticulous detailing, skin pore detailing, '
                                                    'hyper sharpness, perfect without deformations.')
                        n_prompt = gr.Textbox(label="Default Negative Prompt",
                                              value='painting, oil painting, illustration, drawing, art, sketch, oil painting, '
                                                    'cartoon, CG Style, 3D render, unreal engine, blurring, dirty, messy, '
                                                    'worst quality, low quality, frames, watermark, signature, jpeg artifacts, '
                                                    'deformed, lowres, over-smooth')
                        with gr.Row():
                            with gr.Column():
                                linear_CFG = gr.Checkbox(label="Linear CFG", value=True)
                                spt_linear_CFG = gr.Slider(label="CFG Start", minimum=1.0,
                                                                maximum=9.0, value=default_setting.spt_linear_CFG_Quality, step=0.5)
                            with gr.Column():
                                linear_s_stage2 = gr.Checkbox(label="Linear Stage2 Guidance", value=False)
                                spt_linear_s_stage2 = gr.Slider(label="Guidance Start", minimum=0.,
                                                                maximum=1., value=0., step=0.05)
                        with gr.Row():
                            with gr.Column():
                                diff_dtype = gr.Radio(['fp32', 'fp16', 'bf16'], label="Diffusion Data Type", value="fp16",
                                                      interactive=True)
                            with gr.Column():
                                ae_dtype = gr.Radio(['fp32', 'bf16'], label="Auto-Encoder Data Type", value="bf16",
                                                    interactive=True)
                            with gr.Column():
                                color_fix_type = gr.Radio(["None", "AdaIn", "Wavelet"], label="Color-Fix Type", value="Wavelet",
                                                          interactive=True)
                            with gr.Column():
                                model_select = gr.Radio(["v0-Q", "v0-F"], label="Model Selection", value="v0-Q",
                                                        interactive=True)

                with gr.Column():
                    gr.Markdown("<center>Stage2 Output</center>")
                    if not args.use_image_slider:
                        result_gallery = gr.Gallery(label='Output', show_label=False, elem_id="gallery1")
                    else:
                        result_gallery = ImageSlider(label='Output', show_label=False, elem_id="gallery1")
                    with gr.Row():
                        with gr.Column():
                            denoise_button = gr.Button(value="1. Denoise preview (Stage 1)")
                        with gr.Column():
                            llave_button = gr.Button(value="2. Caption with LLaVA")
                        with gr.Column():
                            diffusion_button = gr.Button(value="3. Restore (Stage 2)")
                    auto_button = gr.Button(value="Run all steps", variant="primary")
                    status_box = gr.Textbox(label="Last run", interactive=False, value="")
                    with gr.Row():
                        with gr.Column():
                            param_setting = gr.Dropdown(["Quality", "Fidelity"], interactive=True, label="Param Setting",
                                                       value="Quality")
                        with gr.Column():
                            restart_button = gr.Button(value="Reset Param", scale=2)
                    with gr.Accordion("Feedback", open=False):
                        fb_score = gr.Slider(label="Feedback Score", minimum=1, maximum=5, value=3, step=1,
                                             interactive=True)
                        fb_text = gr.Textbox(label="Feedback Text", value="", placeholder='Please enter your feedback here.')
                        submit_button = gr.Button(value="Submit Feedback")
    with gr.Row():
        gr.Markdown(claim_md)
        event_id = gr.Textbox(label="Event ID", value="", visible=False)

    simple_button.click(fn=simple_enhance,
                        inputs=[simple_input, simple_style, simple_size, simple_describe, simple_text],
                        outputs=[simple_output, simple_status])
    llave_button.click(fn=llave_process, inputs=[denoise_image, temperature, top_p, qs], outputs=[prompt])
    denoise_button.click(fn=stage1_process, inputs=[input_image, gamma_correction],
                         outputs=[denoise_image])
    stage2_ips = [input_image, prompt, a_prompt, n_prompt, num_samples, upscale, edm_steps, s_stage1, s_stage2,
                  s_cfg, seed, s_churn, s_noise, color_fix_type, diff_dtype, ae_dtype, gamma_correction,
                  linear_CFG, linear_s_stage2, spt_linear_CFG, spt_linear_s_stage2, model_select]
    stage2_outs = [result_gallery, event_id, fb_score, fb_text, status_box]
    diffusion_button.click(fn=stage2_process, inputs=stage2_ips, outputs=stage2_outs)
    auto_chain = auto_button.click(fn=stage1_process, inputs=[input_image, gamma_correction],
                                   outputs=[denoise_image])
    if use_llava:
        auto_chain = auto_chain.success(fn=auto_caption,
                                        inputs=[denoise_image, prompt, temperature, top_p, qs], outputs=[prompt])
    auto_chain.success(fn=stage2_process, inputs=stage2_ips, outputs=stage2_outs)
    preset_outputs = [edm_steps, s_cfg, s_stage2, s_stage1, s_churn, s_noise, a_prompt, n_prompt,
                      color_fix_type, linear_CFG, linear_s_stage2, spt_linear_CFG, spt_linear_s_stage2,
                      model_select]
    restart_button.click(fn=apply_preset, inputs=[param_setting], outputs=preset_outputs)
    param_setting.change(fn=apply_preset, inputs=[param_setting], outputs=preset_outputs)
    submit_button.click(fn=submit_feedback, inputs=[event_id, fb_score, fb_text], outputs=[fb_text])
block.launch(server_name=server_ip, server_port=server_port, auth=auth, theme=gr.themes.Soft())
