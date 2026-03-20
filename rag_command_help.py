import os
import re
from bs4 import BeautifulSoup

from chromadb import PersistentClient
from chromadb.utils import embedding_functions

import requests

from command_builderV2 import CommandBuilder
import command_builder

builder = CommandBuilder("commands.json")
ALLOWED_TOKENS  = command_builder.extract_allowed_words(builder.tree)
############################################
# SETTINGS
############################################

COMMAND_INDEX = "out_commands.txt"
DOC_ROOT = "./doc"
VECTOR_DB =  os.path.join(os.path.dirname(__file__), "vector_db")

EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen3-coder:30b"
OLLAMA_URL = "http://localhost:11434/api/chat"

############################################
# LOAD HTML AND SPLIT INTO CHUNKS
############################################
html_cache = {}

def load_html_chunks(path, command):

    MAX_CHUNK = 500
    MIN_CHUNK = 40

    # Load HTML from cache
    if path in html_cache:
        text = html_cache[path]

    else:
        if not os.path.exists(path):
            return []

        with open(path, "r", encoding="utf-8") as f:
            html = f.read()

        soup = BeautifulSoup(html, "html.parser")

        # remove scripts/styles
        for tag in soup(["script", "style"]):
            tag.decompose()

        text = soup.get_text("\n")

        # normalize spaces but KEEP newlines
        text = re.sub(r"[ \t]+", " ", text)

        html_cache[path] = text


    lines = text.split("\n")

    chunks = []
    current = []

    for line in lines:

        line = line.strip()

        if line == "":

            if current:

                chunk = " ".join(current).strip()

                if len(chunk) > MIN_CHUNK:

                    if len(chunk) > MAX_CHUNK:
                        for i in range(0, len(chunk), MAX_CHUNK):
                            chunks.append(chunk[i:i+MAX_CHUNK])
                    else:
                        chunks.append(chunk)

                current = []

        else:
            current.append(line)

    if current:

        chunk = " ".join(current).strip()

        if len(chunk) > MIN_CHUNK:

            if len(chunk) > MAX_CHUNK:
                for i in range(0, len(chunk), MAX_CHUNK):
                    chunks.append(chunk[i:i+MAX_CHUNK])
            else:
                chunks.append(chunk)


    docs = []

    for c in chunks:

        doc = f"""
Command: {command}

Documentation:
{c}
"""

        docs.append(doc)

    return docs

############################################
# PARSE COMMAND INDEX
############################################
processed_html = set()

def parse_commands():

    docs = []

    with open(COMMAND_INDEX, "r", encoding="utf-8") as f:

        for i, line in enumerate(f):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            command_id = parts[0]
            html_ref = parts[1]

            command_words = command_id.replace(".", " ")

            html_file = html_ref.split("#")[0]

            html_path = os.path.join(DOC_ROOT, html_file)
            if html_path in processed_html:
                continue

            processed_html.add(html_path)
            chunks = load_html_chunks(html_path, command_words)

            docs.extend(chunks)

            if i % 500 == 0:
                print("Processed", i)

    return docs


############################################
# BUILD VECTOR DATABASE
############################################

def build_vector_db(docs):

    VECTOR_DB = os.path.join(os.path.dirname(__file__), "vector_db")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = PersistentClient(path=VECTOR_DB)

    collection = client.get_or_create_collection(name="docs",  embedding_function=embed_fn)

    BATCH_SIZE = 200

    for i in range(0, len(docs), BATCH_SIZE):

        batch_docs = docs[i:i+BATCH_SIZE]
        batch_ids = [str(x) for x in range(i, i+len(batch_docs))]

        collection.add(
            documents=batch_docs,
            ids=batch_ids
        )

        print(f"Indexed {i}")

    return collection


############################################
# LOAD EXISTING DATABASE
############################################

def load_vector_db():

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )

    client = PersistentClient(path=VECTOR_DB)

    collection = client.get_collection(
        name="docs",
        embedding_function=embed_fn
    )

    return collection

############################################
# ASK QUESTIONS
############################################
conversation = []

def ask_loop(collection):

    while True:

        question = input("\nAsk question (or exit): ")

        if question.lower() == "exit":
            break

        # 1️⃣ Try JSON command builder
        keywords = extract_keywords_with_llm(question)
        keywords = [k for k in keywords if k in ALLOWED_TOKENS ]
        normalized_input = " ".join(keywords)
        print("DEBUG keywords:", normalized_input)
        result = builder.handle(normalized_input)

        if isinstance(result, dict):

            command = result["command"]
            source = result["source"]

            # 2️⃣ Use command as query for RAG
            results = collection.query(
                query_texts=[command],
                n_results=3
            )

            context = "\n\n".join(results["documents"][0])

            final = format_final_answer(command, context, source)

            print(final)
            continue

        elif isinstance(result, str):
            print(result)
            continue

        # 3️⃣ Fallback → normal RAG
        results = collection.query(
            query_texts=[question],
            n_results=5
        )

        context = "\n\n".join(results["documents"][0])

        answer = ask_llm(question, context)

        print("\nAnswer:\n")
        print(answer)

        # store conversation
        conversation.append({"role": "user", "content": question})
        conversation.append({"role": "assistant", "content": response["message"]["content"]})

############################################
# REMENBER the previous question
############################################

def ask_llm(question, context):

    messages = []

    # system prompt
    messages.append({
        "role": "system",
        "content": "You are a documentation assistant for simulation commands."
    })

    # previous conversation
    messages.extend(conversation[-6:])  # keep last 3 exchanges

    # add retrieved docs
    messages.append({
        "role": "system",
        "content": "Documentation:\n" + context
    })

    # new question
    messages.append({
        "role": "user",
        "content": question
    })

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False
        }
    )
    data = response.json()
    answer = data["message"]["content"]

    return answer

############################################
# final answer
############################################
def format_final_answer(command, context, source=None):

    explanation = context.split("\n")[0][:300]

    result = f"\n✅ Command:\n{command}\n"

    if explanation:
        result += f"\n📘 Explanation:\n{explanation}\n"

    if source:
        result += f"\n🔗 Documentation:\n{source}\n"

    return result


############################################
# MAIN
############################################

def extract_keywords_with_llm(user_input):
    prompt = f"""
    You are a command parser.

    Extract ONLY valid command keywords from the sentence.

    Rules:
    - Keep ONLY technical command keywords
    - REMOVE words like: create, use, from, to, command, want, with, etc.
    - Reorder keywords into correct command order
    - KEEP hyphenated keywords exactly as written
    - DO NOT split names like ball-zone or component-id
    - Output ONLY words separated by spaces
    - NO explanations

    Examples:

    Input: create zone from joint results
    Output: zone joint results

    Input: enable group results on zone joint
    Output: zone joint results group

    Input: I want to create a ball-zone with range component-id 21
    Output: ball-zone range component-id

    Now:

    Input: {user_input}
    Output:
    """

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "stream": False
        }
    )

    data = response.json()
    text = data["message"]["content"].strip()

    text = text.replace(",", " ")
    text = " ".join(text.split())

    # keeps hyphenated tokens intact
    keywords = list(dict.fromkeys(text.split()))
    return keywords
############################################
# MAIN
############################################

def main():

    if not os.path.exists(VECTOR_DB):

        print("Parsing documentation...")

        docs = parse_commands()

        print("Total chunks:", len(docs))

        collection = build_vector_db(docs)

    else:

        print("Loading existing vector database...")

        collection = load_vector_db()

    ask_loop(collection)


if __name__ == "__main__":
    main()