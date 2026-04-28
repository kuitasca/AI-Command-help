"""
Build commands_py.json from out_commands.txt
Parses variable information from HTML spans and creates hierarchical command tree
"""

import re
import json
import sys
from collections import defaultdict


def read_commands_file(filename):
    """
    Read out_commands.txt and parse each line
    Format: command_id SPACE url SPACE signature_with_html
    
    The command_id is always dot-separated (e.g., block.contact.apply)
    The URL starts with a path like "3dec/..." or "pfc/..."
    Everything else is the HTML signature
    
    Returns: dict {command_id -> {url}}
    """
    commands_data = {}
    warnings = []
    
    with open(filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip('\n')
            if not line.strip():
                continue
            
            # Split first by space to get command_id and rest
            parts = line.split(None, 1)  # Split on first whitespace
            
            if len(parts) < 1:
                warnings.append(f"Line {line_num} is empty, skipping")
                continue
            
            command_id = parts[0].strip()
            rest = parts[1].strip() if len(parts) > 1 else ""
            
            # command_id must end with a letter/number or dash (no space)
            if not command_id or '.' not in command_id:
                warnings.append(f"Line {line_num}: invalid command ID '{command_id}', skipping")
                continue
            
            # Now split rest into url and signature
            # URL starts with a path like "3dec/...", "pfc/...", "common/...", etc.
            # and ends at the first space AFTER ".html" is found (like C++ code does)
            # URL can contain: alphanumeric, dash, slash, underscore, dot, hash, plus, colon
            url_match = re.match(r'^([a-z0-9\-/_+#:\.]+)\s+(.*)$', rest)
            
            if not url_match:
                warnings.append(f"Line {line_num}: could not parse URL, skipping")
                continue
            
            url = url_match.group(1)
            signature = url_match.group(2)
            
            commands_data[command_id] = {
                "url": url,
            }
    
    if warnings:
        print(f"\n⚠ Warnings (first 10):")
        for w in warnings[:10]:
            print(f"  {w}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more warnings")
    
    return commands_data

def build_tree_structure(commands_data):
    """
    Build hierarchical tree from dot-separated command IDs
    E.g., "block.contact.apply" becomes: block -> contact -> apply
    
    Each line in the file represents a command entry.
    - Leaf nodes (in file): get url, inputs, and cleaned signature as title
    - Intermediate nodes (not in file): get "noop" url,  cmdname
    
    Returns: root node dict
    """
    
    # Root node ID for tracking
    node_counter = [0]  # For generating index-based IDs
    
    tree = {
        "cmdname": "root",
        "helpUrl": "",
        "children": {}  # Use dict temporarily for easier building
    }
    
    # First pass: create all nodes bottom-up
    for full_command_id in sorted(commands_data.keys()):
        parts = full_command_id.split('.')
        
        # Navigate/create path in tree
        current = tree
        current_path = []
        
        for i, part in enumerate(parts):
            current_path.append(part)
            full_path = ".".join(current_path)
            
            # Ensure children dict exists
            if "children" not in current:
                current["children"] = {}
            
            # Create node if doesn't exist
            if part not in current["children"]:
                current["children"][part] = {
                    "cmdname": part.lower() if part.lower() != "adummy" else '',
                    "helpUrl": "noop",  # Default for intermediate nodes
                    "children": {}
                }
                node_counter[0] += 1
            
            current = current["children"][part]
        
        # This node IS in the commands_data, so it's a leaf node
        # Update its metadata with real data from file
        cmd_data = commands_data[full_command_id]
        current["helpUrl"] = cmd_data["url"]
    
    # Convert children dicts to lists (for final JSON)
    def finalize_node(node):
        if "children" in node and isinstance(node["children"], dict):
            node["children"] = [finalize_node(node["children"][k]) for k in sorted(node["children"].keys())]
        else:
            if "children" not in node:
                node["children"] = []
        return node
    
    return finalize_node(tree)

def createCommandJsonTree(input_file, output_file):

    print(f"Building command tree from {input_file}...")
    
    # Read commands
    commands_data = read_commands_file(input_file)
    print(f"✓ Read {len(commands_data)} commands from {input_file}")
    
    # Display sample
    sample_cmds = list(commands_data.items())[:3]
    print(f"\nSample commands:")
    for cmd_id, data in sample_cmds:
        print(f"    URL: {data['url'][:60]}...")

    # Build tree
    print(f"\nBuilding tree structure...")
    tree = build_tree_structure(commands_data)
    
    # Count nodes
    def count_nodes(node):
        return 1 + sum(count_nodes(child) for child in node.get("children", []))
    
    total_nodes = count_nodes(tree)
    print(f"✓ Tree has {total_nodes} nodes")
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tree, f, ensure_ascii=False, indent=4)
    
    print(f"\n✓ Saved to {output_file}")
    
    # Display root info
    print(f"\nRoot node:")
    print(f"  Cmdname: {tree['cmdname']}")
    print(f"  Children count: {len(tree['children'])}")
    root_children = [c['cmdname'] for c in tree['children'][:5]]
    print(f"  Top-level commands (first 5): {root_children}")

def createFishJsonTree(input_file, output_file):
    """
    Build hierarchical fish.json tree from out_fish.txt
    
    Fish commands use dot(.) separation for full path hierarchy.
    Each node's cmdname is the complete dot-separated path.
    
    Example:
        contact.activate → root "contact" → child "contact.activate"
        contact.group.list.all → root "contact" → "contact.group" → "contact.group.list" → "contact.group.list.all"
    
    File format: fish_name url signature_with_html
    """
    print(f"Building fish tree from {input_file}...")
    
    fish_data = {}
    warnings = []
    
    # Read and parse file
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.rstrip('\n')
                if not line.strip():
                    continue
                
                # Parse: fish_name url signature_with_html
                parts = line.split(None, 2)  # Split on first 2 whitespaces
                
                if len(parts) < 2:
                    warnings.append(f"Line {line_num}: insufficient parts, skipping")
                    continue
                
                fish_name = parts[0].strip()
                url = parts[1].strip()
                signature = parts[2].strip() if len(parts) > 2 else ""
                
                # Validate fish_name (must have dots for hierarchy)
                if not fish_name or '.' not in fish_name:
                    warnings.append(f"Line {line_num}: invalid fish name '{fish_name}', skipping")
                    continue
                
                # Store data
                fish_data[fish_name] = {
                    "url": url,
                    "signature": signature
                }
        
        if warnings:
            print(f"⚠ Warnings (first 5):")
            for w in warnings[:5]:
                print(f"  {w}")
            if len(warnings) > 5:
                print(f"  ... and {len(warnings) - 5} more")
        
        print(f"✓ Read {len(fish_data)} fish commands")
        
    except Exception as e:
        print(f"Error reading file: {e}")
        return False
    
    # Build tree structure
    # Group by root (first part before first dot)
    roots = {}
    
    for fish_name in sorted(fish_data.keys()):
        # Split by dots to get hierarchy
        parts = fish_name.split('.')
        root_name = parts[0]
        
        # Initialize root if not exists
        if root_name not in roots:
            roots[root_name] = {
                "cmdname": root_name,
                "helpUrl": "noop",
                "children": {}  # Use dict for building, convert to list later
            }
        
        # Navigate/create hierarchy under this root
        current = roots[root_name]["children"]
        
        for i in range(1, len(parts)):
            # Build the full path up to this level
            full_path = ".".join(parts[:i+1])
            
            # Create node if doesn't exist
            if full_path not in current:
                current[full_path] = {
                    "cmdname": full_path,
                    "helpUrl": "noop",  # Default for intermediate nodes
                    "children": {}
                }
            
            # If this is the last part (leaf node), set the actual URL
            if i == len(parts) - 1:
                current[full_path]["helpUrl"] = fish_data[fish_name]["url"]
            
            # Move to next level
            current = current[full_path]["children"]
    
    # Convert dict-based children to list format for JSON
    def finalize_node(node):
        if "children" in node and isinstance(node["children"], dict):
            # Sort children by key and convert to list
            children_list = []
            for key in sorted(node["children"].keys()):
                child_node = finalize_node(node["children"][key])
                children_list.append(child_node)
            node["children"] = children_list
        else:
            if "children" not in node:
                node["children"] = []
        return node
    
    # Finalize all roots
    for root_name in roots:
        finalize_node(roots[root_name])
    
    # Create a master root that contains all command groups
    master_root = {
        "cmdname": "root",
        "helpUrl": "",
        "children": [roots[root_name] for root_name in sorted(roots.keys())]
    }
    
    # Save to file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(master_root, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Saved to {output_file}")
        
        # Display stats
        print(f"\nFish tree structure:")
        print(f"  Root groups: {len(roots)}")
        total_cmds = sum(len(roots[r]["children"]) for r in roots)
        print(f"  Total commands: {len(fish_data)}")
        print(f"  Groups: {', '.join(sorted(roots.keys())[:5])}{'...' if len(roots) > 5 else ''}")
        
        return True
        
    except Exception as e:
        print(f"Error writing output file: {e}")
        return False


def main():
    if len(sys.argv) < 2:
        print("Usage: python build_json_tree.py < 1")
        sys.exit(1)
    arg = sys.argv[1]  # First argument after script name
    print(f"Received argument: {arg}")
    # for debugging
    # arg = "doc"  # Hardcoded for now, can be changed to sys.argv[1] for dynamic input
    createCommandJsonTree(arg+"/out_commands.txt", arg+"/commands.json")
    createFishJsonTree(arg+"/out_fish.txt", arg+"/fish.json")

if __name__ == "__main__":
    main()
