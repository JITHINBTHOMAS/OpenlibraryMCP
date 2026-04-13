import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_openai import AzureChatOpenAI

async def main():
    client = MultiServerMCPClient(
        {
            "openlibrary": {
                "transport": "http",
                "url": "http://localhost:8000/mcp", 
            }
        }
    )

    tools = await client.get_tools()
    print(f"Loaded {len(tools)} tools from MCP server.")

    deployment_name = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    
    llm = AzureChatOpenAI(
        azure_deployment=deployment_name,
        temperature=0,
    )

    agent = create_agent(llm, tools)

    print("\nAsking agent to search for Lord of the Rings...")
    response = await agent.ainvoke(
        {"messages":[{"role": "user", "content": "Find the author 'J.K. Rowling', get her full profile details to tell me her birth date, and then list 5 of her works."}]}
    )
    
    print("\n" + "="*50)
    print("🔍 DIAGNOSTIC LOG: WHAT ACTUALLY HAPPENED")
    print("="*50)
    
    for msg in response["messages"]:
        if msg.type == "ai" and getattr(msg, "tool_calls", None):
            for tool_call in msg.tool_calls:
                print(f"\n🤖 LLM REQUESTED TOOL: {tool_call['name']}")
                print(f"   LLM PROVIDED ARGS: {tool_call['args']}")
                
        elif msg.type == "tool":
            print(f"\n🛠️ RAW TOOL RESULT RETURNED TO LLM:")
            
            # Convert the list of content blocks into a string
            if isinstance(msg.content, list):
                # Extract text from standard LangChain content blocks
                texts =[b.get("text", str(b)) if isinstance(b, dict) else str(b) for b in msg.content]
                raw_text = "\n".join(texts)
            else:
                raw_text = str(msg.content)
                
            # Now we can safely slice the string
            preview = raw_text[:500] + ("..." if len(raw_text) > 500 else "")
            print(preview)
            
    print("\n" + "="*50)
    print("🗣️ FINAL AGENT RESPONSE:")
    print("="*50)
    print(response["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())