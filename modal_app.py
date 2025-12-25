import modal

app = modal.App("paperbot")

image = (
    modal.Image.debian_slim()
    .pip_install("transformers", "torch", "accelerate", "pymupdf", "requests")
)

MODELS = [
    "Qwen/Qwen2-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",  # 3B fits on T4
]

@app.function(gpu="T4", image = image, timeout = 300)
def summarize_paper(pdf_url, model_name):
    import requests
    import pymupdf
    from transformers import pipeline

    response = requests.get(pdf_url)
    doc = pymupdf.open(stream = response.content, filetype = "pdf")

    text = ""
    for page in doc:
        text += page.get_text("text")
    doc.close()

    pipe = pipeline(
        "text-generation",
        #model = "meta-llama/Llama-3.2-1B-Instruct",
        model = model_name,
        device = "cuda"
    )

    prompt = f"""Read this academic paper and provide:
            1. The problem being solved (1-2 sentences)
            2. The key insight or approach (2-3 sentences)
            3. Main results (1-2 sentences)

            Paper text:
            {text[:6000]}"""

    messages = [{"role": "user", "content": prompt}]
    result = pipe(messages, max_new_tokens = 500)
    return result[0]["generated_text"][-1]["content"]

@app.local_entrypoint()
def main():
    url = "https://arxiv.org/pdf/2309.06180"  # vLLM/PagedAttention paper

    for model in MODELS:
        print("="*50)
        print(f"Mode: {model}")
        print("="*50)
        result = summarize_paper.remote(url, model)
        print(result)