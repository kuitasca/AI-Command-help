"""
RAG Command Help v6 - Improved pipeline with accurate command matching + vector DB context
- Accurate command matching using keyword filtering only (no OpenAI ranking)
- Vector DB documentation context retrieval for natural language explanations
- Full hierarchies with ancestors and children from handle2()
- OpenAI API integration for explanations with rich context
"""
from __future__ import annotations
import ctypes
import signal
import os
import re
import sys
import json
import threading
import traceback
from urllib.parse import urldefrag, unquote

from chromadb.config import Settings
from fastapi.params import Query
from websockets.protocol import SERVER
sys.stdout.reconfigure(encoding="utf-8")


import argparse

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional

from bs4 import BeautifulSoup

from chromadb import PersistentClient
from chromadb.utils import embedding_functions

import requests

from command_builderV2 import CommandBuilder, extract_allowed_words
import time

def ts():
    return time.perf_counter()
######################################################
# Parent process dies => we exit too (watchdog) LINUX
# ####################################################
def enable_parent_death_signal():
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)

        # Race-condition check:
        # parent may have died before prctl was set
        if os.getppid() == 1:
            os._exit(1)


############################################
# SETTINGS
############################################
def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


DOC_ROOT = os.path.join(app_dir(), "doc")
COMMANDSJSON_VECTOR_DB = os.path.join(DOC_ROOT, "vector_db_commandsjson")
FISHJSON_VECTOR_DB = os.path.join(DOC_ROOT, "vector_db_fishjson")

EMBED_MODEL = "all-MiniLM-L6-v2"

## OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-3.5-turbo"  # Use gpt-3.5-turbo (available to all), or gpt-4 if you have access
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

COMMANDS_JSON_PATH = os.path.join(DOC_ROOT, "commands.json")
builder = CommandBuilder(COMMANDS_JSON_PATH)
ALLOWED_COMMAND_TOKENS = extract_allowed_words(builder.tree)

FISH_JSON_PATH = os.path.join(DOC_ROOT, "fish.json")
builderFish = CommandBuilder(FISH_JSON_PATH)
ALLOWED_FISH_TOKENS = extract_allowed_words(builderFish.tree)

############################################
# BUILD COMMANDS INDEX (commands + docs)
############################################
def load_command_documentation_index(arg):
    """Load existing command documentation vector DB."""
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    if arg == "isCommands":
        client = PersistentClient(path=COMMANDSJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
    else: # isFish
        client = PersistentClient(path=FISHJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name="command_docs",
        embedding_function=embed_fn
    )
    return collection


def build_command_documentation_index(arg):
    print("Building command documentation index..." + arg)

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = None
    if arg == "isCommands": 
        client = PersistentClient(path=COMMANDSJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
    else: # isFish
        client = PersistentClient(path=FISHJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
    
    collection = client.get_or_create_collection (
        name="command_docs",
        embedding_function=embed_fn
    )

    # clear old content first
    existing_count = collection.count()
    if existing_count > 0:
        print(f"Clearing existing command_docs collection ({existing_count} docs)...")
        old = collection.get(include=[])
        if old.get("ids"):
            collection.delete(ids=old["ids"])

    documents = []
    ids = []
    metadatas = []
    doc_id_counter = 0
    seen_help_paths = set()
    skipped_no_help = 0
    skipped_noop = 0
    missing_files = 0
    loaded_files = 0

    def clean_html_to_text(html):
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if line]
        return "\n".join(lines)

    def traverse(node, parent_tokens):
        nonlocal doc_id_counter, skipped_no_help, skipped_noop, missing_files, loaded_files

        cmdname = node.get("cmdname", "").strip()
        help_url = node.get("helpUrl", "").strip()
        children = node.get("children", [])

        current_tokens = append_cmd_token(parent_tokens, cmdname)
        command_path = " ".join(current_tokens).strip()

        if help_url:
            if help_url.lower() == "noop":
                skipped_noop += 1
            else:
                help_path, fragment = urldefrag(help_url)
                help_path = unquote(help_path)
                help_path = os.path.normpath(help_path)

                if help_path and help_path not in seen_help_paths:
                    seen_help_paths.add(help_path)

                    file_path = os.path.normpath(os.path.join(DOC_ROOT, help_path))

                    if os.path.exists(file_path):
                        try:
                            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                                raw = f.read()

                            doc_text = clean_html_to_text(raw) if file_path.lower().endswith((".html", ".htm")) else raw

                            full_text = (
                                f"Command Path: {command_path}\n"
                                f"Command Name: {cmdname}\n"
                                f"Help URL: {help_url}\n"
                                f"Help Path: {help_path}\n\n"
                                f"Documentation:\n{doc_text}"
                            )

                            documents.append(full_text)
                            ids.append(str(doc_id_counter))
                            metadatas.append({
                                "cmdname": cmdname,
                                "path": command_path,
                                "helpUrl": help_url,
                                "helpPath": help_path,
                                "source_file": file_path
                            })

                            doc_id_counter += 1
                            loaded_files += 1

                            if loaded_files % 100 == 0:
                                print(f"Prepared {loaded_files} documentation files...")
                        except Exception as e:
                            print(f"Error reading {file_path}: {e}")
                    else:
                        missing_files += 1
                        if missing_files <= 20:
                            print(f"Missing doc file: {file_path}")
        else:
            skipped_no_help += 1

        for child in children:
            traverse(child, current_tokens)

    if arg == "isCommands":
        traverse(builder.tree, [])
    else: # isFish
        traverse(builderFish.tree, [])

    print(f"Prepared docs: {len(documents)}")
    print(f"Unique help paths: {len(seen_help_paths)}")
    print(f"Loaded files: {loaded_files}")
    print(f"Missing files: {missing_files}")
    print(f"Skipped noop: {skipped_noop}")
    print(f"Skipped empty helpUrl: {skipped_no_help}")

    if not documents:
        print("No command documentation found.")
        return collection

    batch_size = 50
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i+batch_size],
            ids=ids[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size]
        )
        print(f"Indexed batch {i} to {i + len(documents[i:i+batch_size]) - 1}")

    print(f"Indexed {len(documents)} command documentation entries.")
    return collection
############################################
# BUILD COMMANDS INDEX (Vector DB of command titles/paths)
############################################
def append_cmd_token(path_keywords, cmdname):
    token = cmdname.split()[0].strip() if cmdname else ""
    if not token or token.lower() == "root":
        return path_keywords
    return path_keywords + [token]

def build_commands_index(arg):
    """
    Index all commands from commands.json/fish.json into a vector DB.
    Each document is a command path for semantic search.
    """
    commands_docs = []
    doc_id_counter = [0]

    def traverse(node, path_keywords):
        cmdname = node.get("cmdname", "").strip()

        current_path = append_cmd_token(path_keywords, cmdname)
        command_str = " ".join(current_path)

        first_token = cmdname.split()[0].strip() if cmdname else ""

        if cmdname and first_token.lower() != "root":
            doc_text = (
                f"Command Path: {command_str}\n"
                f"Command Name: {cmdname}\n"
                f"Keywords: {command_str} {cmdname}"
            )
            commands_docs.append(doc_text)
            doc_id_counter[0] += 1

        for child in node.get("children", []):
            traverse(child, current_path)

    if arg == "isCommands":
        traverse(builder.tree, [])
    else: # isFish
        traverse(builderFish.tree, [])

    print(f"Indexed {len(commands_docs)} commands")

    # Build vector DB
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = None
    collection = None
    if arg == "isCommands":
        client = PersistentClient(path=COMMANDSJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection(
            name="commands",
            embedding_function=embed_fn
        )
    else: # isFish
        client = PersistentClient(path=FISHJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection(
            name="commands",
            embedding_function=embed_fn
        )

    # Add to collection
    BATCH_SIZE = 200
    for i in range(0, len(commands_docs), BATCH_SIZE):
        batch_docs = commands_docs[i:i+BATCH_SIZE]
        batch_ids = [str(x) for x in range(i, i+len(batch_docs))]
        collection.add(documents=batch_docs, ids=batch_ids)
        print(f"Indexed commands batch {i}")

    return collection

def load_commands_index(arg):
    """Load existing commands vector DB."""
    t0 = ts()
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    if arg == "isCommands":
        client = PersistentClient(path=COMMANDSJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
        collection = client.get_collection(name="commands", embedding_function=embed_fn)
    else: # isFish
        client = PersistentClient(path=FISHJSON_VECTOR_DB,settings=Settings(anonymized_telemetry=False))
        collection = client.get_collection(name="commands", embedding_function=embed_fn)
    print(f"[load_commands_index] complete total={ts() - t0:.3f}s", flush=True)
    return collection


############################################
# GET CONTEXT FROM VECTOR DB
############################################

def get_context_from_vector_db(keywords_str, doc_collection, top_n=3):
    """
    Query documentation vector DB to retrieve relevant context chunks.
    Returns: formatted context string with top chunks
    """
    if not doc_collection:
        print("[CONTEXT] Documentation DB not available")
        return ""
    
    try:
        print(f"[CONTEXT] Querying documentation for: {keywords_str}")
        results = doc_collection.query(
            query_texts=[keywords_str],
            n_results=top_n
        )
        
        if results and results["documents"] and len(results["documents"]) > 0:
            chunks = results["documents"][0]
            context = "Documentation context:\n" + "\n\n".join(chunks[:top_n])
            print(f"  → Retrieved {len(chunks)} context chunks")
            return context
    except Exception as e:
        print(f"Error querying documentation DB: {e}")
    
    return ""

############################################
# SEMANTIC SEARCH - Get candidate commands
############################################

def search_commands_semantically(user_query, collection, top_n=20):
    """
    Vector search to get top candidate commands.
    Returns: list of command paths
    """
    results = collection.query(
        query_texts=[user_query],
        n_results=top_n
    )

    candidates = []
    docs = results.get("documents", [])
    print("[DEBUG] Raw vector docs:")
    for d in docs[0][:5]:
        print(d[:200])
    if docs and len(docs) > 0:
        for doc in docs[0]:
            cmd_path = None

            # New format:
            # Command Path: ...
            # Command Name: ...
            match = re.search(r"Command Path:\s*(.*)", doc)
            if match:
                cmd_path = match.group(1).strip()

            # Backward compatibility with old format:
            # Command: {path}. Title: {title}
            if not cmd_path:
                match = re.search(r"Command:\s*(.*?)\. Title:", doc)
                if match:
                    cmd_path = match.group(1).strip()

            if cmd_path:
                candidates.append(cmd_path)

    return candidates
############################################
# KEYWORD FILTER - Ensure results contain query keywords
############################################

def filter_by_keywords(candidates, user_query):
    """
    Filter candidates to keep only those that contain most query keywords.
    Ensures results are keyword-relevant, not just semantically similar.
    
    Returns: filtered list of candidates, sorted by keyword match score
    """
    query_words = set(user_query.lower().split())
    query_words = {w for w in query_words if len(w) > 2}  # Ignore short words
    
    if not query_words:
        return candidates
    
    scored_candidates = []
    for cmd_path in candidates:
        cmd_words = set(cmd_path.lower().split())
        # Count how many query keywords appear in the command
        matches = len(query_words.intersection(cmd_words))
        match_ratio = matches / len(query_words) if query_words else 0
        
        scored_candidates.append((cmd_path, match_ratio, matches))
    
    # Sort by match ratio (descending), then by number of matches
    scored_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
    
    # Keep only candidates with at least 60% keyword match
    filtered = [cmd for cmd, ratio, _ in scored_candidates if ratio >= 0.6]
    
    # If no results meet 60% threshold, return top 50% of candidates anyway
    if not filtered:
        filtered = [cmd for cmd, _, _ in scored_candidates[:max(1, len(scored_candidates)//2)]]
    # If no results meet threshold, keep only candidates with at least one keyword match
    #3if not filtered:
    
    ##    filtered = [cmd for cmd, ratio, matches in scored_candidates if matches > 0]
    # If still nothing, return empty

    return filtered

def normalize_extracted_keywords(keywords, db=None):
    normalized = []
    for kw in keywords:
        kw = kw.strip().lower()
        if db == "fish":
            if kw in ALLOWED_FISH_TOKENS:
                normalized.append(kw)
        else:
            if kw in ALLOWED_COMMAND_TOKENS:
                normalized.append(kw)
    return list(dict.fromkeys(normalized))

def lookup_helpurl_by_cmdname_path(path_str, tree):
    """Walk the cmdname tree to find helpUrl for a space-separated command path."""
    tokens = path_str.lower().split()
    node = tree
    found_url = ""
    for token in tokens:
        for child in node.get("children", []):
            first = child.get("cmdname", "").split()[0].lower()
            if first == token:
                node = child
                url = child.get("helpUrl", "")
                if url and url != "noop":
                    found_url = url
                break
    return found_url

def get_context_from_vector_db_filtered(keywords_str, doc_collection, helpPath_filter, top_n=3):
    """Query doc DB filtered by helpPath metadata for targeted documentation."""
    try:
        results = doc_collection.query(
            query_texts=[keywords_str],
            n_results=top_n,
            where={"helpPath": {"$eq": helpPath_filter}}
        )
        if results and results["documents"] and results["documents"][0]:
            chunks = results["documents"][0]
            return "Documentation context:\n" + "\n\n".join(chunks[:top_n])
    except Exception as e:
        print(f"[CONTEXT] Filtered query failed ({e}), falling back to unfiltered")
    return get_context_from_vector_db(keywords_str, doc_collection, top_n=top_n)

############################################
# GET FULL HIERARCHIES
############################################

# def get_command_hierarchies(command_paths):
#     """
#     For each command path, use handle2() to get full hierarchy with ancestors and children.
#     Returns: list of JSON strings (from handle2)
#     """
#     results = []
#     for cmd_path in command_paths:
#         # Use handle2 to get full hierarchies
#         matches = builder.handle2(cmd_path, top_n=20, min_score=1)
#         if matches:
#             results.extend(matches)
#     return results

############################################
# UNIFIED SEARCH FUNCTION - IMPROVED (No OpenAI ranking)
############################################

def search_commands_optimized(user_query, commands_collection, top_n=10):
    """
    Improved optimized pipeline with keyword filtering (no OpenAI ranking):
    1. Vector search → top 20 candidates (semantic matching)
    2. Keyword filter → keep results with matching keywords (exact keyword matching)
    3. Get full hierarchies with handle2()
    
    Response time: <500ms
    """
    print(f"\n[SEARCH] Query: {user_query}")

    # Vector search (semantic matching)
    print("[STEP 1] Vector search...")
    candidates = search_commands_semantically(user_query, commands_collection, top_n=20)
    print(f"  → Found {len(candidates)} semantic candidates")

    if not candidates:
        print("  → No candidates found")
        return None
    print("[DEBUG] Candidates:")
    for c in candidates:
        print("   ", c)
    # Keyword filter (exact keyword matching)
    print("[STEP 2] Keyword filtering...")
    filtered = filter_by_keywords(candidates, user_query)
    print(f"  → Filtered to {len(filtered)} keyword-matching results")

    # Cap at top_n
    filtered = filtered[:top_n]
    return filtered


############################################
# KEYWORD EXTRACTION
############################################

def extract_keywords_with_llm(user_input):
    prompt = f"""
        You are a command keyword translator and normalizer for Itasca simulation software
        (3DEC, FLAC3D, PFC).

        Your task:
        1. Read the user's sentence in ANY language.
        2. Translate command-related words to ENGLISH.
        3. Normalize them into valid Itasca command keywords.
        4. Output ONLY the final ENGLISH keywords.

        STRICT RULES:
        - ALWAYS output ENGLISH only
        - NEVER output Spanish, Portuguese, French, or any non-English word
        - KEEP ONLY technical command keywords
        - REMOVE generic words like: create, use, to, command, want, with, enable, apply, get, set, show
        - KEEP words that are part of hyphenated command keywords
        - If consecutive words form one command keyword, JOIN them with a hyphen
        - Reorder keywords into correct command order (widest scope first)
        - KEEP hyphenated keywords exactly as written
        - DO NOT explain anything
        - DO NOT write sentences
        - OUTPUT ONLY space-separated keywords

        Examples:
        Input: zonas generar desde topografia
        Output: zone generate from-topography

        Input: generar zonas desde topografia
        Output: zone generate from-topography

        Input: zone generate using from topography
        Output: zone generate from-topography

        Input: building blocks edges
        Output: building-blocks edge

        Input: stress acumulate
        Output: accumulate-stress

        Input: ball acumulate stress
        Output: ball accumulate-stress

        Now convert this input to ENGLISH command keywords only:

        Input: {user_input}
        Output:
        """

    try:
        response = requests.post(
            OPENAI_URL,
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": OPENAI_MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            },
            timeout=30
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Error extracting keywords: {e}")
        # Fallback: return input as-is
        text = user_input

    text = text.replace(",", " ")
    text = " ".join(text.split())

    # keeps hyphenated tokens intact
    keywords = list(dict.fromkeys(text.split()))
    return keywords

############################################
# HELPER - Save results to file for debugging
############################################

def save_matches_to_file(result, filename):
    """
    Saves the given result to a text file.
    If the file exists, it will be overwritten.
    """
    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(str(result) + "\n")
        print(f"Result saved successfully to '{filename}'.")
    except OSError as e:
        print(f"Error writing to file: {e}")

############################################
# URL RESOLVER - Fix relative doc URLs in LLM responses
############################################

# def resolve_doc_urls(text: str) -> str:
#     """Rewrite relative doc URLs in LLM markdown responses to absolute local paths."""
#     doc_root_url = DOC_ROOT.replace("\\", "/")

#     def replace_url(m):
#         label = m.group(1)
#         url = m.group(2)
#         # Leave already-absolute URLs alone
#         if re.match(r'^(https?://|file://|/|[A-Za-z]:[/\\\\])', url):
#             return m.group(0)
#         abs_path = f"{doc_root_url}/{url}"
#         return f"[{label}]({abs_path})"

#     return re.sub(r'\[([^\]]+)\]\(([^)]+)\)', replace_url, text)

############################################
# OPENAI HELPER - Ask OpenAI for explanations
############################################

conversation = []

def ask_openai(question, context):
    """Get OpenAI explanation based on question and context."""
    # Check if API key is configured
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable not set!")
        return "Error: OpenAI API key not configured. Please set OPENAI_API_KEY environment variable."
    
    messages = []

    messages.append({
        "role": "system",
        "content": "You are a documentation assistant for Itasca simulation software commands. Always respond in ENGLISH only, regardless of the input language."
    })

    # Add conversation history (last 3 exchanges)
    messages.extend(conversation[-6:])

    if context:
        messages.append({
            "role": "system",
            "content": f"{context}"
        })

    messages.append({
        "role": "user",
        "content": question
    })

    try:
        response = requests.post(
            OPENAI_URL,
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": OPENAI_MODEL,
                "messages": messages
            },
            timeout=30
        )
        response.raise_for_status()  # Raise exception for bad status codes
        data = response.json()
        #return data["choices"][0]["message"]["content"]
        answer = data["choices"][0]["message"]["content"]

        if context:
            pairs = re.findall(r'Command:\s*(.+)\nSyntax:[^\n]*\nDoc:\s*(.+)', context)
            refs = []
            seen = set()
            for cmd, url in pairs:
                url = url.strip()
                if url and url.lower() != "noop" and url not in seen:
                    seen.add(url)
                    if url not in answer:
                        label = f"{cmd.strip()} documentation"
                        refs.append(f"[{label}]({url})")
            if refs:
                answer += "\n\n**Reference:** " + " | ".join(refs)

        return answer
    except requests.exceptions.ConnectionError as e:
        print(f"Connection error to OpenAI: {e}")
        return f"Error: Could not reach OpenAI API server. Check your internet connection."
    except requests.exceptions.Timeout as e:
        print(f"Timeout connecting to OpenAI: {e}")
        return f"Error: Request to OpenAI timed out."
    except requests.exceptions.HTTPError as e:
        print(f"OpenAI API error: HTTP {response.status_code}")
        try:
            error_data = response.json()
            error_msg = error_data.get("error", {}).get("message", "Unknown error")
            print(f"  Details: {error_msg}")
        except:
            pass
        
        if response.status_code == 400:
            return f"Error 400: Bad request. Check that the model '{OPENAI_MODEL}' is available. Try using 'gpt-3.5-turbo' instead."
        elif response.status_code == 401:
            return f"Error 401: OpenAI API key is invalid or expired."
        elif response.status_code == 429:
            return f"Error 429: Rate limit exceeded. Too many requests to OpenAI."
        else:
            return f"Error {response.status_code}: OpenAI API error. {error_msg if 'error_msg' in locals() else ''}"
    except Exception as e:
        print(f"Unexpected error: {e}")
        return f"Error generating explanation: {str(e)}"
    

############################################
# FASTAPI SERVER
############################################

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import threading
from typing import Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException

app = FastAPI()
SERVER = None
CONTROL_TOKEN: str = ""
_shutdown_requested = threading.Event()

def request_shutdown(reason: str) -> None:
    global SERVER

    if _shutdown_requested.is_set():
        return

    _shutdown_requested.set()
    print(f"[watchdog] shutdown requested: {reason}", flush=True)

    if SERVER is not None:
        SERVER.should_exit = True


def watch_parent_stdin() -> None:
    """
    Exit when stdin reaches EOF.
    Qt keeps stdin open while the parent lives.
    On normal stop, Qt closes the write channel.
    On crash/forced stop, the pipe usually closes too.
    """
    try:
        print("[watchdog] stdin watcher started", flush=True)
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        if stream is None:
            print("[watchdog] stdin unavailable; stdin watcher disabled", flush=True)
            return

        while True:
            chunk = stream.read(1)
            if chunk in (b"", ""):
                print("[watchdog] stdin EOF detected", flush=True)
                request_shutdown("stdin-eof")
                return
    except Exception as exc:
        print(f"[watchdog] stdin watcher disabled: {exc}", flush=True)

def watch_parent_pid_windows(parent_pid: int) -> None:
    if os.name != "nt" or parent_pid <= 0:
        return

    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        WAIT_OBJECT_0 = 0x00000000
        INFINITE = 0xFFFFFFFF

        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(
            SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            parent_pid,
        )

        if not handle:
            print(f"[watchdog] parent watcher disabled: could not open parent pid {parent_pid}", flush=True)
            return

        try:
            result = kernel32.WaitForSingleObject(handle, INFINITE)
            if result == WAIT_OBJECT_0:
                request_shutdown("parent-exited")
            else:
                print(f"[watchdog] parent wait failed: result={result}", flush=True)
        finally:
            kernel32.CloseHandle(handle)

    except Exception as exc:
        print(f"[watchdog] parent-pid watcher disabled: {exc}", flush=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_commands_collection = None
_documentation_collection = None

_fish_collection = None
_fish_documentation_collection = None

app_state = {
    "ready": False,
    "init_started": False,
    "init_error": None,
}

def initialize_indexes(arg):
    global _commands_collection, _documentation_collection
    global _fish_collection, _fish_documentation_collection
    
    t0 = ts()

    try:
        print(f"[init] begin elapsed=0.000s", flush=True)

        t = ts()
        print(f"[init] before PersistentClient total={ts() - t0:.3f}s", flush=True)
        if(arg == "isCommands"):
            client = PersistentClient(
                path=COMMANDSJSON_VECTOR_DB,
                settings=Settings(anonymized_telemetry=False)
            )
        else: # fish
            client = PersistentClient(
                path=FISHJSON_VECTOR_DB,
                settings=Settings(anonymized_telemetry=False)
            )
        print(f"[init] after PersistentClient step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)

        t = ts()
        print(f"[init] before list_collections total={ts() - t0:.3f}s", flush=True)
        existing = [c.name for c in client.list_collections()]
        print(f"[init] existing collections: {existing}", flush=True)
        print(f"[init] after list_collections step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)

        t = ts()
        if(arg == "isCommands"): 
            if "commands" not in existing: # collection doesn't exist, build it
                print(f"[init] Building commands index... total={ts() - t0:.3f}s", flush=True)
                _commands_collection = build_commands_index(arg)
            else:
                print(f"[init] Loading commands index... total={ts() - t0:.3f}s", flush=True)
                _commands_collection = load_commands_index(arg)
            print(f"[init] commands step done step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)
        else: # isFish
            if "commands" not in existing: # collection doesn't exist, build it
                print(f"[init] Building fish  index... total={ts() - t0:.3f}s", flush=True)
                _fish_collection = build_commands_index(arg)
            else:
                print(f"[init] Loading fish  index... total={ts() - t0:.3f}s", flush=True)
                _fish_collection = load_commands_index(arg)
            print(f"[init] fish step done step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)
    
        t = ts()
        if(arg == "isCommands"): 
            if "command_docs" not in existing:
                print(f"[init] Building command documentation index... total={ts() - t0:.3f}s", flush=True)
                _documentation_collection = build_command_documentation_index(arg)
            else:
                print(f"[init] Loading command documentation index... total={ts() - t0:.3f}s", flush=True)
                _documentation_collection = load_command_documentation_index(arg)
                if _documentation_collection.count() == 0:
                    print(f"[init] command_docs exists but is empty. Rebuilding... total={ts() - t0:.3f}s", flush=True)
                    _documentation_collection = build_command_documentation_index(arg)
            print(f"[init] docs step done step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)
        else: # isFish
            if "command_docs" not in existing:
                print(f"[init] Building command documentation index... total={ts() - t0:.3f}s", flush=True)
                _fish_documentation_collection = build_command_documentation_index(arg)
            else:
                print(f"[init] Loading command documentation index... total={ts() - t0:.3f}s", flush=True)
                _fish_documentation_collection = load_command_documentation_index(arg)
                if _fish_documentation_collection.count() == 0:
                    print(f"[init] command_docs exists but is empty. Rebuilding... total={ts() - t0:.3f}s", flush=True)
                    _fish_documentation_collection = build_command_documentation_index(arg)
            print(f"[init] docs step done step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)

        t = ts()
        if(arg == "isCommands"): 
            commands_count = _commands_collection.count() if _commands_collection else None
            docs_count = _documentation_collection.count() if _documentation_collection else None
        else: # isFish
            commands_count = _fish_collection.count() if _fish_collection else None
            docs_count = _fish_documentation_collection.count() if _fish_documentation_collection else None

        print(f"[init] Commands count: {commands_count}", flush=True)
        print(f"[init] Docs count: {docs_count}", flush=True)
        print(f"[init] count step done step={ts() - t:.3f}s total={ts() - t0:.3f}s", flush=True)

        app_state["ready"] = True
        app_state["init_error"] = None
        print(f"[init] complete total={ts() - t0:.3f}s", flush=True)

    except Exception as e:
        import traceback
        app_state["ready"] = False
        app_state["init_error"] = repr(e)
        print(f"[init] FAILED total={ts() - t0:.3f}s error={e!r}", flush=True)
        traceback.print_exc()

@app.on_event("startup")
async def startup():
    t0 = ts()
    print(f"[startup] begin elapsed=0.000s", flush=True)
    if not app_state["init_started"]:
        app_state["init_started"] = True
        #threading.Thread(target=initialize_commands_indexes, daemon=True).start()
        threading.Thread(
            target=initialize_indexes,
            args=("isCommands",), 
            daemon=True
        ).start()
        threading.Thread(
            target=initialize_indexes,
            args=("isFish",), 
            daemon=True
        ).start()
    print(f"[startup] returned quickly elapsed={ts() - t0:.3f}s", flush=True)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ready": app_state["ready"],
        "init_started": app_state["init_started"],
        "init_error": app_state["init_error"],
    }

class AskRequest(BaseModel):
    query: Optional[str] = None

def build_local_explanation(commands, doc_context, query):
    """Format local retrieval results when OpenAI is unavailable."""
    lines = ["[Offline mode — OpenAI unavailable]\n"]
    if commands:
        lines.append(f"Commands related to '{query}':")
        for c in (commands[:5] if isinstance(commands, list) else []):
            name = c["command"] if isinstance(c, dict) else c
            src = c.get("source", "") if isinstance(c, dict) else ""
            lines.append("  • " + name + (f"  ({src})" if src else ""))
    else:
        lines.append(f"No commands matched '{query}'.")
    if doc_context:
        cleaned = doc_context.replace("Documentation context:\n", "").strip()
        lines.append(f"\nRelevant documentation:\n{cleaned[:800]}")
    return "\n".join(lines)

@app.post("/ask")
def ask(
    req: Optional[AskRequest] = None,
    db: Optional[str] = Query(None)):
    
    """
    Unified endpoint that returns commands + explanation in one JSON response.
    
    Pipeline:
    1. Extract keywords from user query
    2. Search for matching commands (keyword filtering - accurate)
    3. Retrieve documentation context from vector db
    4. Combine with OpenAI for natural language explanation
    
    Response format:
    {
        "type": "response",
        "query": "original question",
        "has_commands": true/false,
        "explanation": "OpenAI explanation based on commands + documentation context",
        "count": number of commands found,
        "results": [command JSON strings]
    }
    """

    t0 = ts()
    print(f"\n=== /ask received query='{req.query if req else None}' db='{db}' ===", flush=True)
    print(f"[/ask] begin ready={app_state['ready']} total=0.000s", flush=True)

    if app_state["init_error"]:
        print(f"[/ask] init error after {ts() - t0:.3f}s", flush=True)
        raise HTTPException(status_code=500, detail=app_state["init_error"])

    if not app_state["ready"]:
        print(f"[/ask] not ready after {ts() - t0:.3f}s", flush=True)
        raise HTTPException(status_code=503, detail="Server still initializing")
    
    question = req.query.strip()
    if not question:
        return {"type": "error", "message": "Empty query"}
    
    try:
        # Normalize db parameter
        db_type = db.lower().strip() if db else "commands"
        if db_type not in ("commands", "fish"):
            db_type = "commands"
        
        print(f"[DB] Using database: {db_type}", flush=True)
        
        # Step 1: Extract keywords
        print(f"\n=== Processing query: {question} ===")

        keywords = extract_keywords_with_llm(question)
        if not keywords or (len(keywords) == 1 and keywords[0].startswith("Error")):
            print("[KEYWORDS] LLM unavailable, using raw query as fallback")
            keywords = question.lower().split()
        filtered_keywords = normalize_extracted_keywords(keywords, db_type)

        if filtered_keywords:
            normalized_input = " ".join(filtered_keywords)
        else:
            normalized_input = " ".join(keywords)

        print(f"[KEYWORDS] Extracted: {normalized_input}")

        # Step 2: Vector search, then resolve helpUrls via cmdname tree
        print("[STEP 2] Running vector search + cmdname tree resolution...")
        b = builder if db_type == "commands" else builderFish
        doc_col = _documentation_collection if db_type == "commands" else _fish_documentation_collection
        vec_col = _commands_collection if db_type == "commands" else _fish_collection

        raw_paths = search_commands_optimized(normalized_input, vec_col, top_n=10)
        tree_matches = []
        if raw_paths:
            for path in raw_paths:
                url = lookup_helpurl_by_cmdname_path(path, b.tree)
                if url:
                    tree_matches.append({"command": path, "syntax": path, "source": url, "score": 0})

        commands = []
        doc_context = None

        if tree_matches:
            print(f"  → Tree resolved {len(tree_matches)} matches with helpUrl (primary path)")
            commands = tree_matches

            top_source = tree_matches[0]["source"]
            print(f"[STEP 3] Retrieving targeted documentation for: {top_source}")
            doc_context = get_context_from_vector_db_filtered(
                normalized_input,
                doc_col,
                helpPath_filter=top_source,
                top_n=3
            )
        else:
            print("  → No tree match; using raw vector results")
            commands = [{"command": p, "syntax": p, "source": "", "score": 0} for p in (raw_paths or [])]
            print(f"[COMMANDS] Fallback found {len(commands)} candidates")

            print("[STEP 3] Retrieving broad documentation context...")
            doc_context = get_context_from_vector_db(normalized_input, doc_col, top_n=3)

        # Step 4: Build combined context for OpenAI
        explanation_context = ""
        if commands:
            lines = []
            for m in commands[:3]:
                lines.append(f"Command: {m['command']}\nSyntax: {m['syntax']}\nDoc: {m['source']}")
            explanation_context += "Matched Commands:\n" + "\n\n".join(lines) + "\n\n"
            print(f"[CONTEXT] Appended {len(commands[:3])} commands")

        if doc_context:
            explanation_context += doc_context
            print("[CONTEXT] Appended documentation context")
        else:
            print("[CONTEXT] No documentation context retrieved")

        # Step 5: Generate OpenAI explanation with combined context
        print("[LLM] Calling OpenAI for explanation...")
        answer = ask_openai(question, explanation_context)
        print(f"[LLM] Response: {answer[:100] if answer else 'None'}...")

        offline_mode = False
        if not answer or answer.startswith("Error:"):
            if answer:
                print(f"[OFFLINE] OpenAI error: {answer[:80]}")
            else:
                print("[ERROR] ask_openai returned empty/None!")
            answer = build_local_explanation(commands, doc_context, normalized_input)
            offline_mode = True
        
        #answer = resolve_doc_urls(answer)
        
        conversation.append({"role": "user", "content": question})
        conversation.append({"role": "assistant", "content": answer})

        # Step 6: Build and return unified response
        response = {
            "type": "response",
            "query": question,
            "has_commands": bool(commands),
            "explanation": answer,
            "count": len(commands),
            "results": commands,
            "offline": offline_mode
        }
        print(f"[SUCCESS] Response prepared with explanation length: {len(answer) if answer else 0}")
        print(f"[/ask] done total={ts() - t0:.3f}s", flush=True)
        return response

    except Exception as e:
        print(f"[EXCEPTION] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "type": "error",
            "message": str(e),
            "traceback": traceback.format_exc()
        }

@app.post("/shutdown")
def shutdown(x_ai_server_token: Optional[str] = Header(default=None, alias="X-AIServer-Token")):
    if CONTROL_TOKEN and x_ai_server_token != CONTROL_TOKEN:
        raise HTTPException(status_code=403, detail="invalid control token")

    request_shutdown("http-shutdown")
    return {"status": "shutdown requested"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7432)
    parser.add_argument("--parent-pid", type=int, default=0)
    parser.add_argument("--control-token", default="")
    return parser.parse_args()


def main() -> int:
    global SERVER, CONTROL_TOKEN
    t0 = ts()
    args = parse_args()
    CONTROL_TOKEN = args.control_token
    
    print(f"[main] start t=0.000s", flush=True)
    print("cwd:", os.getcwd(), flush=True)
    print("argv:", sys.argv, flush=True)
    print("parent pid:", args.parent_pid, flush=True)

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    SERVER = uvicorn.Server(config)

    # Start watchers only after SERVER exists
    # threading.Thread(target=watch_parent_stdin, daemon=True).start()

    # if os.name == "nt" and args.parent_pid > 0:
    #     threading.Thread(
    #         target=watch_parent_pid_windows,
    #         args=(args.parent_pid,),
    #         daemon=True,
    #     ).start()
    if os.name != "nt":
        threading.Thread(target=watch_parent_stdin, daemon=True).start()

    if os.name == "nt" and args.parent_pid > 0:
        threading.Thread(
            target=watch_parent_pid_windows,
            args=(args.parent_pid,),
            daemon=True,
        ).start()
    # Kill the process if the parent process dies (works on Windows where stdin watcher may not be reliable)
    # threading.Thread(
    #     target=monitor_parent,
    #     args=(args.parent_pid,),
    #     daemon=True
    # ).start()
    
    print(f"[main] About to run uvicorn... elapsed={ts() - t0:.3f}s", flush=True)
    SERVER.run()
    print(f"[main] Uvicorn exited. elapsed={ts() - t0:.3f}s", flush=True)
    return 0
"""
def is_process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def monitor_parent(parent_pid: int):
    while True:
        time.sleep(2)
        if not is_process_alive(parent_pid):
            print(f"Parent process {parent_pid} is gone. Shutting down.")
            os._exit(0)   # immediate exit
"""
if __name__ == "__main__":
    # Check configuration before starting server
    if not OPENAI_API_KEY:
        print("\n" + "="*60)
        print("ERROR: OPENAI_API_KEY environment variable not set!")
        print("="*60)
        print("\nTo fix this, set the environment variable:")
        print("  Windows (PowerShell): $env:OPENAI_API_KEY='your-api-key'")
        print("  Windows (CMD):        set OPENAI_API_KEY=your-api-key")
        print("  Linux/Mac:            export OPENAI_API_KEY='your-api-key'")
        print("\nOr create a .env file with: OPENAI_API_KEY=your-api-key")
        print("="*60 + "\n")
        sys.exit(1)
    
    print(f"✓ Server starting with model: {OPENAI_MODEL}")
    print(f"✓ API Key configured", flush=True)
    
    enable_parent_death_signal() # Ensure we exit if parent process dies (Linux)
    raise SystemExit(main())
