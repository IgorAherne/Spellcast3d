Spellcast3D itself is free and open source, under the AGPL-3.0 license (see code\LICENSE).
The AI tools it runs keep their own licenses. In short, if you want to SELL what you make:

	-  Pictures from Qwen-Image 2.1 (the default):    yours, also for commercial work.
	-  Pictures from FLUX.3 Klein (optional):         commercial only under US$5 million yearly revenue.
	-  Pictures from Forge Neo:                       depends on the image model you load.

	-  3D models (Pixal3D, Hi3D, Direct3D-V3):        fine for commercial work itself, some dependencies are non-commercial.

	-  Retopology with Instant Meshes or LATO.2:      fine for commercial work.
	-  Retopology with TriFlow:                       non-commercial only.

	-  Baking (Projection):                           fine for commercial work.



This is a plain-language summary, not legal advice. Each tool's own license is in its repository:

	Qwen-Image 2.1 (Qwen RESEARCH LICENSE AGREEMENT, can sell its generated assets)         
		https://huggingface.co/Qwen/Qwen-Image-2.1

	run by stable-diffusion.cpp (MIT)            	           
		https://github.com/leejet/stable-diffusion.cpp

	FLUX.3 Klein (FLUX Kommunity License)                  
		https://bfl.ai/licensing

	Forge Neo (AGPL-3.0)                                
		https://github.com/IgorAherne/stable-diffusion-webui-forge

	Pixal3D	(MIT)          
		https://github.com/IgorAherne/Pixal3D

	MoGe-2, the camera of a single picture in Pixal3D (its weights: CC BY-NC-SA 4.0, non-commercial use only;
	its code: MIT, its DINOv2 modules Apache 2.0)
		https://huggingface.co/microsoft/moge-2-vitl
		https://creativecommons.org/licenses/by-nc-sa/4.0/

	Hi3D (Hi3D Open License Agreement Version 1.0) 
		https://github.com/hi3d-official/Hi3Dv1.0

	Direct3D-V3 (MIT) by DreamTech, its int8 weights packaged by Mostafa Awad, @MostAadTech (MIT)
		https://github.com/DreamTechAI/Direct3D-V3
		https://huggingface.co/MostAadTech/Direct3D-V3-int8

	DINOv3, Direct3D-V3's picture encoder (DINOv3 License: its text lies beside the encoder in models\direct3d)
		https://github.com/facebookresearch/dinov3

	Instant Meshes (BSD-style)
		https://github.com/IgorAherne/instant-meshes-py

	LATO.2 (MIT)
		https://github.com/IgorAherne/LATO2-stableprojectorz

	TriFlow (ADPNCL 1.0, non-commercial)
		https://github.com/IgorAherne/triflow
		https://github.com/MeshInspector/MeshLib



	The notices those licenses ask to ship with them:
	"Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved."

	"Hi3D is licensed under the Hi3D Open License Agreement Version 1.0. Copyright © 2026 OCEANO HK HOLDING LIMITED. All rights not expressly granted are reserved. The Hi3D trademarks are owned by OCEANO HK HOLDING LIMITED or its applicable affiliate(s)."
	The page shows "Powered by Hi3D 1.0", as Hi3D's license asks.

	"TriFlow: Copyright (c) 2026 Haoxuan Li. Licensed under the Automotive Development Public Non-Commercial License v1.0."
	Spellcast3D runs a modified TriFlow, derived from the TriFlow provided by Haoxuan Li. Its repository above holds that license and lists every change (CHANGES.md).



If you have info about alternatives that can be easily integrated, please write to Igor on discord:

https://discord.gg/yg4dABJpyZ
https://stableprojectorz.com

December 2026
