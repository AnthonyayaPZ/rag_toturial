uv run document_loaders.py
'[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1002)' thrown while requesting HEAD https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/config.json
Retrying in 1s [Retry 1/5].
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|█████████████████| 612/612 [00:00<00:00, 1.46MB/s]
[transformers] You are using a model of type `bert` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.
tokenizer_config.json: 100%|████████| 350/350 [00:00<00:00, 869kB/s]
vocab.txt: 100%|█████████████████| 232k/232k [00:00<00:00, 24.4MB/s]
tokenizer.json: 100%|████████████| 466k/466k [00:00<00:00, 87.5MB/s]
special_tokens_map.json: 100%|██████| 112/112 [00:00<00:00, 316kB/s]
sentence_bert_config.json: 100%|██| 53.0/53.0 [00:00<00:00, 139kB/s]
The plugin langchain_docling will not be loaded because Docling is being executed with allow_external_plugins=false.
The plugin langchain_docling will not be loaded because Docling is being executed with allow_external_plugins=false.
[INFO] 2026-07-08 15:43:28,651 [RapidOCR] base.py:23: Using engine_name: torch
[INFO] 2026-07-08 15:43:28,661 [RapidOCR] device_config.py:57: Using CPU device
[INFO] 2026-07-08 15:43:28,665 [RapidOCR] download_file.py:68: Initiating download: https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.1/torch/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.pth
[INFO] 2026-07-08 15:43:29,215 [RapidOCR] download_file.py:82: Download size: 13.83MB
100%|█████████████████████████| 14.5M/14.5M [00:02<00:00, 5.50MiB/s]
[INFO] 2026-07-08 15:43:31,868 [RapidOCR] download_file.py:95: Successfully saved to: /Users/lipeizhang/Downloads/Agent/RAG/.venv/lib/python3.11/site-packages/rapidocr/models/ch_PP-OCRv4_det_mobile.pth
[INFO] 2026-07-08 15:43:31,877 [RapidOCR] main.py:50: Using /Users/lipeizhang/Downloads/Agent/RAG/.venv/lib/python3.11/site-packages/rapidocr/models/ch_PP-OCRv4_det_mobile.pth