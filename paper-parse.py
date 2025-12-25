#!/usr/bin/env python
import pymupdf
import ollama
import requests
import arxiv

_JSON_PATH = "https://dblp.org/search/publ/api?q=venue:SOSP+year:2024&format=json&h=10"
OLLAMA_MODEL="llama3.1:latest"

KEYWORDS = ["inference", "llm", "serving", "gpu", "memory", "scheduling", "transformer", "model serving"]

def get_papers_from_arxiv(titles):
    client = arxiv.Client()
    found = []
    paper_urls = []

    print(f"Searching for: {titles}")
    for t in titles:
        search = arxiv.Search(query = f'ti:"{t}"', max_results = 1)
        results = list(client.results(search))
        if results:
            found.append(results[0])

    for paper in found:
        print(paper.title)
        print(paper.pdf_url)
        paper_urls.append(paper.pdf_url)
        #print(paper.summary)

    return paper_urls

def is_interesting(paper_title):
    title_lower = paper_title.lower()
    return any(kw in title_lower for kw in KEYWORDS)

def get_titles_from_json(json_path):
    print(f"getting titles from json path: {json_path}")
    resp = requests.get(json_path)
    data = resp.json()
    titles = []

    for paper in data["result"]["hits"]["hit"]:
        t = paper["info"]["title"]
        if is_interesting(t):
            print(t)
            titles.append(t)
    return titles

def extract_text_from_pdf(url):
    response = requests.get(url)
    paper = pymupdf.open(stream=response.content, filetype ="pdf")
    full_text = ""

    try:
        for page in paper:
            full_text += page.get_text("text")
    finally:
        paper.close()
    return full_text

def summarize(paper_text):
    #content = f"summarize this academic paper in 100 words\n\n{paper_text}"
    content = f"""Read this academic paper and provide:
        1. The problem being solved (1-2 sentences)
        2. The key insight or approach (2-3 sentences)  
        3. Main results (1-2 sentences)

        Paper text:
        {paper_text[:8000]}"""
    msg = {"role": "user", "content": content}

    response = ollama.chat(
        model = OLLAMA_MODEL,
        messages = [msg],
    )

    return response["message"]["content"]

def main():
 #   titles = []
 #   titles = get_titles_from_json(_JSON_PATH)
    titles = [
    "Efficient Memory Management for Large Language Model Serving with PagedAttention",
    "Splitwise: Efficient generative LLM inference using phase splitting",
    "MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool",
]
    urls = get_papers_from_arxiv(titles)
    for url in urls:
        paper_txt = extract_text_from_pdf(url)
        summary = summarize(paper_txt)
        print(summary)
        print("-----")

if __name__ == "__main__":
    try:
        ollama.list()
    except Exception:
        print("Ollama isn't running")
        exit(1)
    main()