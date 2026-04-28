import json
import re

def normalize(text):
    # keep hyphens; only normalize dots and whitespace
    text = text.lower().replace(".", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_allowed_words(node, words=None):
    if words is None:
        words = set()

    title = node.get("title", "").strip().lower()

    if title:
        # keep full first token exactly, including hyphens like ball-zone
        first_token = title.split()[0]
        words.add(first_token)

    for child in node.get("children", []):
        extract_allowed_words(child, words)

    return words


class CommandBuilder:
    def __init__(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            self.tree = json.load(f)

    # -----------------------------
    # Public entry point — returns list of match dicts
    # -----------------------------
    def handle(self, user_input, top_n=5, min_score=10):
        query_words = normalize(user_input).split()
        matches = self._search(self.tree, query_words)

        results = []
        seen_urls = set()

        for node, path_nodes, score in matches:
            if score < min_score:
                break
            if len(results) >= top_n:
                break

            source = node.get("helpUrl", "")
            if source in seen_urls:
                continue
            seen_urls.add(source)

            clean_name = self._build_clean_name(path_nodes)
            syntax = self._build_syntax(path_nodes)

            results.append({
                "command": clean_name,
                "syntax": syntax,
                "source": source,
                "score": score,
            })

        return results if results else None

    # -----------------------------
    # Public entry point — returns matched nodes with all JSON properties
    # Children preserved as-is from JSON (not forced to empty)
    # No computed fields (clean_name, syntax, score removed)
    # -----------------------------
    def handle2(self, user_input, top_n=5, min_score=10):
        query_words = normalize(user_input).split()
        matches = self._search(self.tree, query_words)

        results = []
        seen_urls = set()

        for node, path_nodes, score in matches:
            if score < min_score:
                break
            if len(results) >= top_n:
                break

            source = node.get("helpUrl", "")
            if source in seen_urls:
                continue
            seen_urls.add(source)

            # Return the node directly with all its properties
            # Create a copy to avoid modifying the original
            result = dict(node)
            results.append(result)

        return results if results else None

    # -----------------------------
    # Search tree
    # path is a list of (title_str, node_dict) tuples
    # -----------------------------
    def _search(self, node, query_words, path=None):
        if path is None:
            path = []

        matches = []

        title = normalize(node.get("title", ""))
        new_path = path + ([(title, node)] if title else [])

        path_text = " ".join(t for t, _ in new_path).strip()
        query_text = " ".join(query_words)

        score = self._score_match(path_text, query_text)

        if score > 0:
            matches.append((node, new_path, score))

        for child in node.get("children", []):
            matches.extend(self._search(child, query_words, new_path))

        matches.sort(key=lambda x: x[2], reverse=True)
        return matches

    def _score_match(self, title, query):
        title_words = title.split()
        query_words = query.split()

        # Direct word overlap
        matched_query = set(i for i, w in enumerate(query_words) if w in title_words)
        overlap = len(matched_query)

        # Check consecutive query words that form a hyphenated title token
        # e.g., query "from topography" → matches title token "from-topography"
        for i in range(len(query_words)):
            if i in matched_query:
                continue
            for length in range(2, min(4, len(query_words) - i + 1)):
                joined = "-".join(query_words[i:i + length])
                if joined in title_words:
                    new_indices = set(range(i, i + length)) - matched_query
                    matched_query |= new_indices
                    overlap += len(new_indices)
                    break

        if overlap == 0:
            return 0

        score = overlap * 10

        if title == query:
            score += 100
        elif query in title:
            score += 30

        # mild penalty for extra unmatched title words
        score -= max(0, len(title_words) - overlap)

        return score

    # -----------------------------
    # Clean command name — first keyword token of each path node
    # e.g. ["zone b keyword", "list f keyword", "stress"] → "zone list stress"
    # -----------------------------
    def _build_clean_name(self, path_nodes):
        parts = []
        for title, node in path_nodes:
            first = title.strip().split()[0] if title.strip() else ""
            if first:
                parts.append(first)
        return " ".join(parts)

    # -----------------------------
    # Full syntax — each node contributes its keyword + its own inputs
    # e.g. zone → "zone", list <keyword> → "list <keyword>", stress → "stress"
    # result: "zone list <keyword> stress"
    # -----------------------------
    def _build_syntax(self, path_nodes):
        parts = []
        for title, node in path_nodes:
            first = title.strip().split()[0] if title.strip() else ""
            if not first:
                continue
            inputs = node.get("inputs", [])
            rendered = [self._format_input(inp) for inp in inputs]
            if rendered:
                parts.append(first + " " + " ".join(rendered))
            else:
                parts.append(first)
        return " ".join(parts)

    def _format_input(self, inp):
        input_type = inp.get("type", "value")

        # optional -> <type>
        if inp.get("optional", False):
            token = f"<{input_type}>"
        else:
            token = input_type

        # repeatable -> ...
        if inp.get("repeatable", False):
            token += "..."

        return token
