<!-- SECOURSES:START -->
<div align="center">

# CogVideoX Image to Video App: Animate a Picture on Your Own GPU

**SECourses Gradio app for CogVideoX-5B-I2V that turns one picture and a prompt into a 6 second video on your own NVIDIA graphics card.**

<a href="https://www.patreon.com/posts/112848192"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="CogVideoX1.5-5B-I2V Image to Video: 1-Click Windows &amp; Cloud Installers"></a>
<a href="https://furkangozukara.com/apps/cogvideox1-5-5b-i2v-image-to-video-1-click-windows-cloud-installers/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=5UCkMzP2VLE"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[CogVideoX1.5-5B-I2V Image to Video: 1-Click Windows & Cloud Installers](https://www.patreon.com/posts/112848192)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [THUDM/CogVideo](https://github.com/THUDM/CogVideo)

CogVideoX-5B-I2V is an open source image to video model. You give it a picture and a text prompt, and it makes a short clip that starts from that picture. This repository holds the first SECourses web app for it, written in September 2024.

The app later moved to the newer CogVideoX1.5-5B-I2V model, which makes 5 or 10 second clips at 16 FPS. The installers on Patreon set up that newer version on Windows, RunPod and Massed Compute.

## What you get

- Image to video at 720 x 480 with 49 frames, from one input picture and a prompt
- 8-bit loading of the model, with CPU offload, VAE slicing and VAE tiling switches for smaller GPUs
- Optional Real-ESRGAN upscaling of the result from 720 x 480 to 2880 x 1920
- Any number of videos in one run, each with its own seed
- Every result saved in the `outputs` folder as an MP4 and a small GIF

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=5UCkMzP2VLE"><img src="https://img.youtube.com/vi/5UCkMzP2VLE/maxresdefault.jpg" width="100%" alt="Best Open Source Image to Video Generator CogVideoX1.5-5B-I2V Step by Step Windows &amp; Cloud Tutorial"></a><br><a href="https://www.youtube.com/watch?v=5UCkMzP2VLE"><b>Best Open Source Image to Video Generator CogVideoX1.5-5B-I2V Step by Step Windows &amp; Cloud Tutorial</b></a><br><a href="https://furkangozukara.com/videos/best-open-source-image-to-video-generator-cogvideox1-5-5b-i2v-step-by/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 📁 What the files do

| File or folder | Purpose |
| --- | --- |
| `app.py` | Version 2 of the app, with 8-bit loading and defaults for 24 GB GPUs |
| `app3.py`, `app_old.py` | Earlier versions of the same app, kept for reference |
| `pipelines/` | The CogVideoX text, image and video pipelines the app loads |
| `rife/`, `rife_model.py` | RIFE frame interpolation code |
| `utils.py` | Upscaling and video saving helpers |
| `requirements.txt` | Python packages of the September 2024 version |

The app downloads the CogVideoX models, the Real-ESRGAN upscaler and the RIFE model on the first start. The model itself is the work of the [CogVideo project](https://github.com/THUDM/CogVideo).

## ⚠️ Good to know

- Image to video is the part that works in this version. The notes inside the app list text to video, video to video and frame interpolation as open problems.
- Input pictures are resized to 720 x 480, so a landscape picture close to 3:2 gives the best result.
- A detailed prompt that describes the movement helps more than a short one. Keep it under 200 words.
- This version was first announced in [an earlier Patreon post](https://www.patreon.com/posts/112836177). Use the post linked at the top for the current files.

## 📖 Guides on furkangozukara.com

- [CogVideoX1.5-5B-I2V Image to Video: 1-Click Windows & Cloud Installers](https://furkangozukara.com/apps/cogvideox1-5-5b-i2v-image-to-video-1-click-windows-cloud-installers/): CogVideoX1.5-5B-I2V app turns an image into 5 or 10 second videos at 16 FPS; 1280x720 with 81 frames needs about 18 GB VRAM.
- [Wan 2.2 Local Video Generation Requirements and Setup Guide](https://furkangozukara.com/guides/wan-2-2-local-video-generation-guide/): Wan 2.2 local video generation requirements explained, with VRAM per model, supported GPUs, Windows software and the fastest 1-click SwarmUI and Wan2GP setups.
- [MiniMax H3 ComfyUI Video Guide: Setup, VRAM and RTX 5090 Tests](https://furkangozukara.com/guides/minimax-h3-comfyui-swarmui-local-video-guide/): MiniMax H3 in ComfyUI or SwarmUI: files, VRAM by card, settings. RTX 5090, 5.2 s clip: 274.4 s stock 20 steps, 68.7 s 8-step preset, 46.9 s Tela Spark.
- [Open Source AI Video Generation Tutorials: Text to Video, Image to Video & Lip Sync](https://furkangozukara.com/playlists/open-source-video-generation-models/): Run the newest open source AI video models on your own PC or on a cloud GPU.
- [AI Video Generation and Animation Apps](https://furkangozukara.com/topics/ai-video/): Local and cloud AI video: Wan, FramePack, LTX, Ovi, CogVideoX, MiniMax H3, Henge video studio, talking avatars and lip sync, with 1-click installers and tutorials.

## 🧩 Related SECourses apps and posts

- **[FramePack 1-Click Installers: Image-to-Video on Just 6 GB VRAM](https://www.patreon.com/posts/126855226)**: FramePack, lllyasviel's image-to-video model, makes 30 FPS videos up to 120 seconds long in an advanced Gradio app with Sage Attention and Teacache support. ([guide](https://furkangozukara.com/apps/framepack-1-click-installers-image-to-video-on-just-6-gb-vram/))
- **[Wan2GP 1-Click Installer for Windows, RunPod & Massed Compute](https://www.patreon.com/posts/139831592)**: Wan2GP runs Wan 2.1 and Wan 2.2 video models like Wan 2.2 Animate with optimized VRAM use, and this automatic installer sets it up with uv about 100x faster. ([guide](https://furkangozukara.com/apps/wan2gp-1-click-installer-for-windows-runpod-massed-compute/))
- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))

## ❓ Questions and answers

**Where do I download the CogVideoX image to video installer?**

The Windows, RunPod and Massed Compute installers are attached to the [CogVideoX1.5-5B-I2V post on Patreon](https://www.patreon.com/posts/112848192).

**How much VRAM does CogVideoX1.5-5B-I2V need?**

In our tests 81 frames used about 8.9 GB at 576 x 320, 13.9 GB at 1024 x 576 and 18 GB at 1280 x 720. The older app in this repository is set up for 24 GB GPUs.

**How long are the videos?**

The first app makes 49 frames, about 6 seconds. CogVideoX1.5 makes 81 frames for 5 seconds or 161 frames for 10 seconds at 16 FPS.

**Is there a newer image to video model I should use?**

Yes. We now recommend Wan 2.2 Image to Video for new projects. The [Wan 2.2 local guide](https://furkangozukara.com/guides/wan-2-2-local-video-generation-guide/) shows the setup.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
