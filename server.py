import json
import httpx
from typing import Optional, Dict, Any, TypedDict
from fastmcp import FastMCP
from langgraph.graph import StateGraph, START, END

# ==========================================
# HELPER: FORMAT RESPONSES
# ==========================================
def format_response(state: dict) -> str:
    """Ensures the LLM always gets a strictly formatted JSON response."""
    if state.get("error"):
        return json.dumps({"error": state["error"]}, indent=2)
    return json.dumps({"result": state.get("result", {})}, indent=2)

# ==========================================
# 1. TOOL 1: OPENLIBRARY GENERIC GRAPH
# ==========================================
class SearchState(TypedDict):
    endpoint: str
    params: Dict[str, Any]
    result: Optional[Dict[str, Any]]
    error: Optional[str]

async def fetch_openlibrary_api(state: SearchState) -> SearchState:
    """LangGraph Node: Fetches data from OpenLibrary."""
    # Ensure there's no leading slash on the endpoint
    endpoint = state['endpoint'].lstrip("/")
    url = f"https://openlibrary.org/{endpoint}"
    params = {k: v for k, v in state["params"].items() if v is not None}
    
    print(f"\n[SERVER] 🌐 Making OpenLibrary request to: {url}")
    print(f"[SERVER] 📦 With parameters: {params}")
    
    headers = {"User-Agent": "MyLangChainAgent/1.0"}
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, params=params, headers=headers, timeout=30.0)
            response.raise_for_status()
            data = response.json()
            
            # Print a quick summary based on what kind of data came back
            if "docs" in data:
                print(f"[SERVER] ✅ Fetched {len(data['docs'])} search results.")
            elif "entries" in data:
                print(f"[SERVER] ✅ Fetched {len(data['entries'])} works.")
            else:
                print(f"[SERVER] ✅ Fetched individual record successfully.")
                
            # Unpack state first, then overwrite with new values to avoid None overwrites
            return {**state, "result": data, "error": None}
        except Exception as e:
            print(f"[SERVER] ❌ Error fetching data: {str(e)}")
            return {**state, "result": None, "error": str(e)}

ol_workflow = StateGraph(SearchState)
ol_workflow.add_node("fetch_api", fetch_openlibrary_api)
ol_workflow.add_edge(START, "fetch_api")
ol_workflow.add_edge("fetch_api", END)
openlibrary_graph = ol_workflow.compile()


# ==========================================
# 2. TOOL 2: ARCHIVE.ORG SEARCH INSIDE GRAPH
# ==========================================
class InsideBookState(TypedDict):
    item_id: str
    q: str
    hostname: Optional[str]
    path: Optional[str]
    result: Optional[Dict[str, Any]]
    error: Optional[str]

async def fetch_archive_metadata(state: InsideBookState) -> InsideBookState:
    item_id = state['item_id']
    url = f"https://archive.org/metadata/{item_id}"
    print(f"\n[SERVER] 🌐 Fetching Archive.org metadata for item: {item_id}")
    
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(url, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
            
            d1 = data.get("d1") or data.get("d2")
            dir_path = data.get("dir")
            
            if not d1 or not dir_path:
                server = data.get("server")
                if server:
                    d1 = server.split('.')[0]
                else:
                    return {**state, "error": "Could not find d1/d2 or server in metadata."}
            
            hostname = f"{d1}.us.archive.org"
            return {**state, "hostname": hostname, "path": dir_path, "error": None}
        except Exception as e:
            return {**state, "error": f"Metadata fetch failed: {str(e)}"}

async def fetch_inside_data(state: InsideBookState) -> InsideBookState:
    if state.get("error"): return state
    url = f"https://{state['hostname']}/fulltext/inside.php"
    params = {"item_id": state['item_id'], "doc": state['item_id'], "path": state['path'], "q": state['q']}
    
    print(f"[SERVER] 🔎 Searching inside book at: {url}")
    
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(url, params=params, timeout=30.0)
            resp.raise_for_status()
            text_resp = resp.text
            if text_resp.startswith("reply(") and text_resp.endswith(")"):
                text_resp = text_resp[6:-1]
            data = json.loads(text_resp)
            return {**state, "result": data, "error": None}
        except Exception as e:
            return {**state, "error": f"Search inside failed: {str(e)}"}

inside_workflow = StateGraph(InsideBookState)
inside_workflow.add_node("metadata", fetch_archive_metadata)
inside_workflow.add_node("search", fetch_inside_data)
inside_workflow.add_edge(START, "metadata")
inside_workflow.add_edge("metadata", "search")
inside_workflow.add_edge("search", END)
search_inside_graph = inside_workflow.compile()


# ==========================================
# 3. FASTMCP SERVER & TOOL EXPORTS
# ==========================================
mcp = FastMCP("OpenLibrary")

@mcp.tool()
async def search_openlibrary(
    q: Optional[str] = None, title: Optional[str] = None, author: Optional[str] = None,
    fields: Optional[str] = "key,title,author_name,first_publish_year,ia", 
    sort: Optional[str] = None, lang: Optional[str] = None, limit: Optional[int] = None
) -> str:
    """Search OpenLibrary for books. To search inside a book later, ensure you request the 'ia' field."""
    print(f"\n[SERVER] 🛠️ Tool 'search_openlibrary' invoked!")
    initial_state = {
        "endpoint": "search.json", 
        "params": {"q": q, "title": title, "author": author, "fields": fields, "sort": sort, "lang": lang, "limit": limit},
        "result": None, "error": None
    }
    final_state = await openlibrary_graph.ainvoke(initial_state)
    return format_response(final_state)

@mcp.tool()
async def search_inside_book(item_id: str, q: str) -> str:
    """Search for a specific phrase inside the full text of an individual book (requires Archive.org item_id from 'ia')."""
    print(f"\n[SERVER] 🛠️ Tool 'search_inside_book' invoked!")
    initial_state = {"item_id": item_id, "q": q, "hostname": None, "path": None, "result": None, "error": None}
    final_state = await search_inside_graph.ainvoke(initial_state)
    return format_response(final_state)

# ----- AUTHOR TOOLS -----

@mcp.tool()
async def search_authors(q: str) -> str:
    """
    Search for authors by name (e.g., q="j k rowling").
    Returns author keys (e.g., 'OL23919A') which can be used with 'get_author_details' or 'get_author_works'.
    """
    print(f"\n[SERVER] 🛠️ Tool 'search_authors' invoked!")
    initial_state = {"endpoint": "search/authors.json", "params": {"q": q}, "result": None, "error": None}
    final_state = await openlibrary_graph.ainvoke(initial_state)
    return format_response(final_state)

@mcp.tool()
async def get_author_details(author_key: str) -> str:
    """
    Get full profile data on an individual author.
    author_key: The identifier key (e.g., 'OL23919A' or '/authors/OL23919A').
    """
    print(f"\n[SERVER] 🛠️ Tool 'get_author_details' invoked!")
    clean_key = author_key.replace("/authors/", "").strip("/")
    endpoint = f"authors/{clean_key}.json"
    
    initial_state = {"endpoint": endpoint, "params": {}, "result": None, "error": None}
    final_state = await openlibrary_graph.ainvoke(initial_state)
    return format_response(final_state)

@mcp.tool()
async def get_author_works(author_key: str, limit: Optional[int] = 50, offset: Optional[int] = 0) -> str:
    """
    Get a list of works (books) written by a specific author.
    author_key: The identifier key (e.g., 'OL23919A' or '/authors/OL23919A').
    """
    print(f"\n[SERVER] 🛠️ Tool 'get_author_works' invoked!")
    clean_key = author_key.replace("/authors/", "").strip("/")
    endpoint = f"authors/{clean_key}/works.json"
    
    initial_state = {"endpoint": endpoint, "params": {"limit": limit, "offset": offset}, "result": None, "error": None}
    final_state = await openlibrary_graph.ainvoke(initial_state)
    return format_response(final_state)

if __name__ == "__main__":
    print("Starting FastMCP OpenLibrary Server on port 8000...")
    mcp.run(transport="streamable-http")