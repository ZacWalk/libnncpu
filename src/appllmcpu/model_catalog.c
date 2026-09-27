/* model_catalog.c - the models llmcpu offers to download: one entry a model, in the order the menu shows them, the
 * first the recommended default. Each URL pins a publisher revision; size and SHA-256 come from its LFS metadata.
 * Drafters (mtp-*) are left out of the menu; llmcpu suggests them by name for their model. */

#include "models.h"

static const app_catalog_entry app_catalog_entries[] = {
	{DD_STR("gemma-3-1b-q6k"), DD_STR("gemma-3-1b-it-Q6_K.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/"
            "f0b45be0aac41bd6a100a4b5734cad5f67255bfb/gemma-3-1b-it-Q6_K.gguf"),
     UINT64_C(1011738656), DD_STR("078d867f4c0d46ba6249987a8ab80ebff766415e10899522a359a48cefd035f7"),
     DD_STR("Gemma 3 1B instruct, 6-bit: small and quick, the best first model")},
	{DD_STR("gemma-4-e2b-q4km"), DD_STR("gemma-4-E2B-it-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/"
            "0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q4_K_M.gguf"),
     UINT64_C(3106738272), DD_STR("740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"),
     DD_STR("Gemma 4 E2B instruct, 4-bit: Google's newest small model, smarter, ~2x slower")},
	{DD_STR("gemma-3-4b-q4km"), DD_STR("gemma-3-4b-it-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/"
            "5a3566e716d80f709ed7b79817eaf7733d2a1fce/gemma-3-4b-it-Q4_K_M.gguf"),
     UINT64_C(2489894016), DD_STR("04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19"),
     DD_STR("Gemma 3 4B instruct, 4-bit: noticeably smarter, about 4x slower")},
	{DD_STR("gemma-4-e4b-q4km"), DD_STR("gemma-4-E4B-it-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/"
            "bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf"),
     UINT64_C(4977171584), DD_STR("85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87"),
     DD_STR("Gemma 4 E4B instruct, 4-bit: stronger again, about 5x slower")},
	{DD_STR("gemma-4-e4b-qat-q4"), DD_STR("gemma-4-E4B_q4_0-it.gguf"),
     DD_STR("https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/resolve/"
            "4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf"),
     UINT64_C(5154941280), DD_STR("676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee"),
     DD_STR("Gemma 4 E4B trained for 4-bit weights by Google: E4B's best quality under --q4")},
	{DD_STR("gemma-4-12b-q4km"), DD_STR("gemma-4-12b-it-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/"
            "fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf"),
     UINT64_C(7121861440), DD_STR("0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42"),
     DD_STR("Gemma 4 12B instruct, 4-bit: between E4B and 26B A4B; run with --q4 and 16 GB of RAM")},
	{DD_STR("gemma-4-26b-a4b-q4km"), DD_STR("gemma-4-26B-A4B-it-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-GGUF/resolve/"
            "f6e6747823b2912661935db7e0009287c4838073/gemma-4-26B-A4B-it-Q4_K_M.gguf"),
     UINT64_C(16796017248), DD_STR("e19514d9541344001cb7c8eaf88704b8bf2e5d8f4e9aac12402eed360cffdfc4"),
     DD_STR("Gemma 4 26B A4B (mixture of experts), 4-bit: the strongest; run with --q4 and 16 GB of RAM")},
	{DD_STR("llama-3.2-1b-q6k"), DD_STR("Llama-3.2-1B-Instruct-Q6_K.gguf"),
     DD_STR("https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/"
            "b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-Q6_K.gguf"),
     UINT64_C(1021800480), DD_STR("663ac8413e6d64a1412840c76bd1300ac19293454ae6802ff3c9b5543f93b531"),
     DD_STR("Llama 3.2 1B instruct, 6-bit: Meta's small model")},
	{DD_STR("qwen3.5-0.8b-q8"), DD_STR("Qwen3.5-0.8B-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/"
            "004fd086eccea9f7cf867aa07ba328773beef81d/Qwen3.5-0.8B-Q8_0.gguf"),
     UINT64_C(833592096), DD_STR("37ae482d336108d23516fa35e8e0c4126688d81018b87178a18d752a1357814f"),
     DD_STR("Qwen 3.5 0.8B, 8-bit: Alibaba's small hybrid (Gated DeltaNet) model, quick")},
	{DD_STR("qwen3.5-4b-q4km"), DD_STR("Qwen3.5-4B-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/"
            "e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf"),
     UINT64_C(2740937888), DD_STR("00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
     DD_STR("Qwen 3.5 4B, 4-bit: a much stronger Qwen, about 5x slower")},
	{DD_STR("qwen3-4b-2507-q4km"), DD_STR("Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/"
            "a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
     UINT64_C(2497281120), DD_STR("3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
     DD_STR("Qwen3 4B Instruct 2507, 4-bit: a strong all-attention Qwen that answers without thinking")},
	{DD_STR("qwen3.8-27b-q4km"), DD_STR("Qwen3.8-27B-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/"
            "a316ea527fde32c12487be7574e2db5ac2ad2a7e/Qwen3.8-27B-Q4_K_M.gguf"),
     UINT64_C(18973870528), DD_STR("c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747"),
     DD_STR("Qwen 3.8 27B, 4-bit: Alibaba's newest open dense model; run with --q4 and 24 GB of RAM")},
	{DD_STR("qwen3.6-35b-a3b-q4km"), DD_STR("Qwen3.6-35B-A3B-Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/"
            "52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/Qwen3.6-35B-A3B-Q4_K_M.gguf"),
     UINT64_C(20542732576), DD_STR("f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"),
     DD_STR("Qwen 3.6 35B A3B (mixture of experts), 4-bit: a large Qwen that runs fast; use --q4 and 32 GB of RAM")},
	{DD_STR("gemma-3-270m-q8"), DD_STR("gemma-3-270m-it-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/resolve/"
            "e7647be17ae1108f2f605ed061ca0608b171afff/gemma-3-270m-it-Q8_0.gguf"),
     UINT64_C(291545600), DD_STR("0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3"),
     DD_STR("Gemma 3 270M instruct, 8-bit: tiny and very fast, for simple tasks")},
	{DD_STR("functiongemma-270m-q8"), DD_STR("functiongemma-270m-it-q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/functiongemma-270m-it-GGUF/resolve/"
            "2566ce14aedfc14fdd0de955ba67346425e67126/functiongemma-270m-it-q8_0.gguf"),
     UINT64_C(291557792), DD_STR("83940d4dd9676710856f43523bed096164a595a96f6b34771610a03937de5270"),
     DD_STR("FunctionGemma 270M: turns requests into function calls (examples/function_call.c)")},
	{DD_STR("translategemma-4b-q4km"), DD_STR("translategemma-4b-it.Q4_K_M.gguf"),
     DD_STR("https://huggingface.co/mradermacher/translategemma-4b-it-GGUF/resolve/"
            "d37868f759d2f817a43d28dd80cf9f982ffa62fd/translategemma-4b-it.Q4_K_M.gguf"),
     UINT64_C(2489909760), DD_STR("81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330"),
     DD_STR("TranslateGemma 4B, 4-bit: translates between 55 languages (--translate en:de)")},
	{DD_STR("embeddinggemma-300m-q8"), DD_STR("embeddinggemma-300M-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/"
            "0f741b5a6585bd53aeb15cd1372c56f2a0f65e12/embeddinggemma-300M-Q8_0.gguf"),
     UINT64_C(333590944), DD_STR("b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63"),
     DD_STR("EmbeddingGemma 300M: text to vectors, for search and similarity")},
	{DD_STR("embeddinggemma-2-q8"), DD_STR("embeddinggemma-2-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/"
            "6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-Q8_0.gguf"),
     UINT64_C(309855456), DD_STR("2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"),
     DD_STR("EmbeddingGemma 2: newer text embeddings, for texts up to 8K tokens")},
	{DD_STR("gemma-3-1b-bf16"), DD_STR("gemma-3-1b-it-BF16.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/"
            "f0b45be0aac41bd6a100a4b5734cad5f67255bfb/gemma-3-1b-it-BF16.gguf"),
     UINT64_C(2006573344), DD_STR("e6bb6b4ac3fbfbcc6babf3f18ec1d93b7aa34e2f2e9325c6029b8f216da64e22"),
     DD_STR("Gemma 3 1B instruct, 16-bit source weights (for --bf16)")},
	{DD_STR("mtp-gemma-4-e2b-q8"), DD_STR("mtp-gemma-4-E2B-it-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/"
            "2a8538c2e2d4687953a86c422c7c623cfd022880/mtp-gemma-4-E2B-it-Q8_0.gguf"),
     UINT64_C(97817696), DD_STR("c4fba8d43b40c9fab8c3db15ca6ef00fd28192208753f1f038269c176437068a"),
     DD_STR("MTP drafter for Gemma 4 E2B: faster replies, used automatically")},
	{DD_STR("mtp-gemma-4-e4b-q8"), DD_STR("mtp-gemma-4-E4B-it-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/"
            "8903cb408c7df39cde2ed15fac397e6d7be92951/mtp-gemma-4-E4B-it-Q8_0.gguf"),
     UINT64_C(98653280), DD_STR("f38ae62962657c7a6303c49bbb147e9ae23634e911cfa532fac0818c2e18b665"),
     DD_STR("MTP drafter for Gemma 4 E4B: faster replies, used automatically")},
	{DD_STR("mtp-gemma-4-12b-q8"), DD_STR("mtp-gemma-4-12b-it-Q8_0.gguf"),
     DD_STR("https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/"
            "fc034cfff751157913579611efad8462ac1be606/MTP/mtp-gemma-4-12b-it-Q8_0.gguf"),
     UINT64_C(465109248), DD_STR("145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b"),
     DD_STR("MTP drafter for Gemma 4 12B: faster replies, used automatically")},
	{DD_STR("mtp-gemma-4-26b-a4b-q8"), DD_STR("mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
     DD_STR("https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/"
            "1ca99aae748b4b01f609fa51eb23682ee5f00b85/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
     UINT64_C(461766784), DD_STR("ea4f772ffb70e02127c5f142f9ed9af97add7ca0f2bcc7b277244a9771b436bd"),
     DD_STR("MTP drafter for Gemma 4 26B A4B: faster replies, used automatically")},
};

app_catalog app_model_catalog(void)
{
	app_catalog catalog;
	catalog.p = app_catalog_entries;
	catalog.len = sizeof app_catalog_entries / sizeof app_catalog_entries[0];
	return catalog;
}
