# Bahnar--Vietnamese Speech Translation Thesis

Các link dưới đây là những nguồn chính được sử dụng hoặc cần nhắc tới nếu công bố repo thực nghiệm. Không đưa dữ liệu riêng tư, checkpoint tự huấn luyện, API key hoặc token truy cập lên GitHub.

### Mô hình và checkpoint

| Mục đích | Nguồn | Link |
| --- | --- | --- |
| Checkpoint khởi tạo cho fine-tune S2TT | SeamlessM4T v2 Large | https://huggingface.co/facebook/seamless-m4t-v2-large |
| Tài liệu triển khai SeamlessM4T v2 trong Transformers | Hugging Face Transformers | https://huggingface.co/docs/transformers/model_doc/seamless_m4t_v2 |
| Nhận dạng tiếng nói Bahnar/đa ngữ | Omnilingual ASR | https://github.com/facebookresearch/omnilingual-asr |
| Bài báo Omnilingual ASR | arXiv | https://arxiv.org/abs/2511.09690 |
| Bảng kết quả theo từng ngôn ngữ của OmniASR-LLM-7B | Facebook Research | https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv |
| OCR phụ đề từ khung hình video | Chandra OCR | https://github.com/datalab-to/chandra |
| Dịch sơ bộ Bahnar--Việt bằng mô hình nền tảng | Qwen3.5 | https://qwen.ai/blog?id=qwen3.5 |
| Căn chỉnh bằng LLM qua API | Gemini 3 Flash Preview | https://ai.google.dev/gemini-api/docs/models/gemini-3-flash-preview |
| Căn chỉnh/dịch bổ sung bằng LLM qua API | Gemini 3.1 Flash-Lite Preview | https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite-preview |
| Phát hiện vùng có tiếng nói | Silero VAD | https://github.com/snakers4/silero-vad |

### Dữ liệu và nguồn video

| Mục đích | Nguồn | Link |
| --- | --- | --- |
| Dữ liệu song ngữ Bahnar--Việt dùng fine-tune mô hình dịch văn bản ban đầu | BARTBahnar | https://aclanthology.org/2025.lm4uc-1.5/ |
| Nguồn video có tiếng Bahnar và phụ đề tiếng Việt | VTV5 Nhịp sống đồng bào | https://www.youtube.com/@vtv5nhipsong |
| Nguồn video/truyền hình địa phương | Gia Lai TV | https://gialaitv.vn/ |
| Tập validation/test audio | URA Research Group | Chưa công bố công khai; không đưa audio hoặc dữ liệu riêng tư lên GitHub nếu chưa có quyền phát hành. |

### Công cụ xử lý và mã nguồn tham khảo

| Mục đích | Nguồn | Link |
| --- | --- | --- |
| Trích xuất khung hình chứa phụ đề từ video | VideoSubFinder | https://github.com/SWHL/VideoSubFinder |
| Tham khảo triển khai Muon optimizer | karpathy/autoresearch | https://github.com/karpathy/autoresearch |
| Tham khảo Muon scaling | Moonshot AI Moonlight | https://github.com/MoonshotAI/Moonlight |
| Tính BLEU trong thực nghiệm | sacreBLEU | https://github.com/mjpost/sacrebleu |

### Tài liệu nền nên trích dẫn

| Nội dung | Nguồn | Link |
| --- | --- | --- |
| SeamlessM4T | arXiv | https://arxiv.org/abs/2308.11596 |
| Seamless expressive/streaming speech translation | arXiv | https://arxiv.org/abs/2312.05187 |
| BLEU | ACL Anthology | https://aclanthology.org/P02-1040/ |
| Gale--Church sentence alignment | ACL Anthology | https://aclanthology.org/J93-1004/ |
| GMU IWSLT 2025 low-resource speech translation system | arXiv | https://arxiv.org/abs/2505.21781 |
| Dân tộc Ba Na, số liệu dân số | Báo Nhân Dân | https://nhandan.vn/dan-toc-ba-na-post723892.html |
