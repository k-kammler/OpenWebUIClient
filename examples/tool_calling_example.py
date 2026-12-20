"""
Tool Calling / Function Calling Example for OpenWebUI Client

Demonstrates:
- Defining custom tools for the LLM
- Implementing a web search tool
- The model deciding when and how to use tools
- Multi-step tool calling workflows

The LLM doesn't execute tools - it decides WHICH tool to call and with WHAT arguments.
Your code executes the actual functions and returns results to the LLM.
"""

import math
import operator
import sys
from pathlib import Path

# Add parent directory to Python path so we can import openwebui_client
# This allows the example to run from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from openwebui_client import OpenWebUIClient, TOOL_CALLING_MODELS

# Try to import web search library
try:
    from ddgs import DDGS
    SEARCH_AVAILABLE = True
except ImportError:
    SEARCH_AVAILABLE = False


# =============================================================================
# TOOL DEFINITIONS (JSON Schema format - tells the LLM what tools are available)
# =============================================================================

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for CURRENT or RECENT information only. Use ONLY when the user explicitly asks about: (1) recent news or events from 2024-2025, (2) current prices, stock values, or statistics that change frequently, (3) information about very recent releases, updates, or announcements, (4) real-time data like weather or sports scores. Do NOT use for general knowledge questions, historical facts, definitions, explanations, or anything you already know from training.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default: 3, max: 10)"
                }
            },
            "required": ["query"]
        }
    }
}

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Apply one arithmetic operation to one or two numbers. For a calculation with several steps, call it once per step.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide", "power", "sqrt"],
                    "description": "The operation: a + b, a - b, a * b, a / b, a to the power of b, or the square root of a"
                },
                "a": {"type": "number", "description": "The first number"},
                "b": {"type": "number", "description": "The second number, not used by sqrt"}
            },
            "required": ["operation", "a"]
        }
    }
}

GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a given location (simulated for demo)",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and country, e.g., 'Berlin, Germany'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit (default: celsius)"
                }
            },
            "required": ["location"]
        }
    }
}


# =============================================================================
# TOOL IMPLEMENTATIONS (Actual Python functions that do the work)
# =============================================================================

def web_search(query: str = None, num_results: int = 3) -> str:
    """
    Search the web using DuckDuckGo.
    
    Args:
        query: Search query
        num_results: Number of results to return
        
    Returns:
        Formatted search results
    """
    # The arguments come from the model. Without short search words no search runs, so that nothing else of
    # the conversation goes to the search engine.
    if not isinstance(query, str) or not query.strip():
        return "Search error: the search words in query are missing. No search was run."
    if len(query) > 200:
        return "Search error: use at most 200 characters of search words. No search was run."
    if not SEARCH_AVAILABLE:
        return "Web search is not available. Install with: pip install ddgs"

    if isinstance(num_results, bool) or not isinstance(num_results, int):
        num_results = 3
    num_results = max(1, min(num_results, 10))

    try:
        results = list(DDGS().text(query.strip(), max_results=num_results, backend="duckduckgo"))
        
        if not results:
            return f"No results found for: {query}"
        
        # Format results
        formatted = []
        for i, result in enumerate(results, 1):
            title = result.get('title', 'No title')
            body = result.get('body', 'No description')
            href = result.get('href', '')
            formatted.append(f"{i}. {title}\n   {body}\n   URL: {href}")
        
        return "\n\n".join(formatted)
    
    except Exception as e:
        return f"Search error: {str(e)}"


# The calculator takes numbers and one operation from this list. It never runs text from the model as code.
OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "power": math.pow,
}
LARGEST = 1e12  # the largest number the calculator takes or gives back
LARGEST_EXPONENT = 100


def _number(value, name):
    """The value as a float, if it is a number within LARGEST. Text such as '2 + 2' is refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {type(value).__name__}")
    if not math.isfinite(value) or abs(value) > LARGEST:
        raise ValueError(f"{name} must be between -{LARGEST:g} and {LARGEST:g}")
    return float(value)


def calculator(operation: str, a: float, b: float = None) -> str:
    """
    Apply one operation to numbers that the model sends as arguments.

    Args:
        operation: One of add, subtract, multiply, divide, power and sqrt
        a: The first number
        b: The second number, not used by sqrt

    Returns:
        The result or an error message for the model
    """
    try:
        if not isinstance(operation, str) or (operation != "sqrt" and operation not in OPERATIONS):
            raise ValueError(f"unknown operation {operation!r}")
        x = _number(a, "a")
        if operation == "sqrt":
            if x < 0:
                raise ValueError("sqrt needs a number that is not negative")
            result = math.sqrt(x)
        else:
            if b is None:
                raise ValueError(f"{operation} needs the second number b")
            y = _number(b, "b")
            if operation == "divide" and y == 0:
                raise ValueError("division by zero")
            if operation == "power" and abs(y) > LARGEST_EXPONENT:
                raise ValueError(f"the exponent must be between -{LARGEST_EXPONENT} and {LARGEST_EXPONENT}")
            result = OPERATIONS[operation](x, y)
        if not math.isfinite(result) or abs(result) > LARGEST:
            raise ValueError("the result is too large")
    except (ValueError, OverflowError) as error:
        return f"Calculation error: {error}"
    return f"{result:.10g}"


def get_weather(location: str, unit: str = "celsius") -> str:
    """
    Get weather for a location (simulated for demo).
    In a real app, you'd call a weather API like OpenWeatherMap.
    
    Args:
        location: City and country
        unit: Temperature unit
        
    Returns:
        Weather information
    """
    # Simulated weather data for demo
    import random
    
    temp = random.randint(10, 30) if unit == "celsius" else random.randint(50, 86)
    unit_symbol = "°C" if unit == "celsius" else "°F"
    conditions = random.choice(["sunny", "partly cloudy", "cloudy", "light rain"])
    humidity = random.randint(40, 80)
    
    return f"""Weather in {location}:
Temperature: {temp}{unit_symbol}
Conditions: {conditions}
Humidity: {humidity}%
(Note: This is simulated data for demonstration)"""


# =============================================================================
# MAIN EXAMPLE
# =============================================================================

def main():
    print("🧪 Tool Calling / Function Calling Example")
    print("=" * 60)
    
    # Show available tool-calling models
    print(f"\n📋 Models supporting tool calling: {TOOL_CALLING_MODELS}")
    
    # Check web search availability
    if SEARCH_AVAILABLE:
        print("✅ Web search available (ddgs installed)")
    else:
        print("⚠️  Web search unavailable. Install with: pip install ddgs")
    
    # Initialize client
    print("\n🔧 Initializing OpenWebUI client...")
    client = OpenWebUIClient()
    
    # Define all tools and their implementations
    all_tools = [WEB_SEARCH_TOOL, CALCULATOR_TOOL, GET_WEATHER_TOOL]
    tool_functions = {
        "web_search": web_search,
        "calculator": calculator,
        "get_weather": get_weather
    }
    
    # Example 1: Calculator (always works)
    print("\n" + "=" * 60)
    print("🔢 Example 1: Calculator Tool")
    print("-" * 60)
    
    prompt1 = "What is the square root of 144 plus 5 to the power of 3?"
    print(f"Prompt: {prompt1}")
    print("\n🔄 Model is deciding which tool to use...")
    
    response1 = client.invoke_with_tools(
        prompt1,
        tools=[CALCULATOR_TOOL],
        tool_functions={"calculator": calculator}
    )
    print(f"\n✅ Response:\n{response1}")
    
    # Example 2: Weather (simulated)
    print("\n" + "=" * 60)
    print("🌤️ Example 2: Weather Tool (Simulated)")
    print("-" * 60)
    
    prompt2 = "What's the weather like in Tokyo, Japan?"
    print(f"Prompt: {prompt2}")
    print("\n🔄 Model is deciding which tool to use...")
    
    response2 = client.invoke_with_tools(
        prompt2,
        tools=[GET_WEATHER_TOOL],
        tool_functions={"get_weather": get_weather}
    )
    print(f"\n✅ Response:\n{response2}")
    
    # Example 3: Web Search - queries that SHOULD trigger search
    if SEARCH_AVAILABLE:
        print("\n" + "=" * 60)
        print("🔍 Example 3: Web Search - Recent News (SHOULD search)")
        print("-" * 60)
        
        # This should trigger web search - asking for recent/current news
        prompt3 = "What are the latest developments in AI from December 2025?"
        print(f"Prompt: {prompt3}")
        print("\n🔄 Model should use web search for current news...")
        
        response3 = client.invoke_with_tools(
            prompt3,
            tools=[WEB_SEARCH_TOOL],
            tool_functions={"web_search": web_search}
        )
        print(f"\n✅ Response:\n{response3[:500]}..." if len(response3) > 500 else f"\n✅ Response:\n{response3}")
        
        print("\n" + "=" * 60)
        print("🔍 Example 4: General Knowledge (should NOT search)")
        print("-" * 60)
        
        # This should NOT trigger web search - general knowledge
        prompt4 = "What is photosynthesis?"
        print(f"Prompt: {prompt4}")
        print("\n🔄 Model should answer directly without searching...")
        
        response4 = client.invoke_with_tools(
            prompt4,
            tools=[WEB_SEARCH_TOOL],
            tool_functions={"web_search": web_search}
        )
        print(f"\n✅ Response:\n{response4[:500]}..." if len(response4) > 500 else f"\n✅ Response:\n{response4}")
    
    # Example 5: Using use_web parameter (simpler API)
    print("\n" + "=" * 60)
    print("🌐 Example 5: Using use_web=True Parameter")
    print("-" * 60)
    print("The use_web parameter provides a simpler way to enable web search.")
    print("It automatically adds the web search tool when needed.\n")
    
    # Query that benefits from web search
    prompt5a = "What are the current trending topics on GitHub in December 2025?"
    print(f"Prompt (with use_web=True): {prompt5a}")
    print("🔄 Processing with web search enabled...")
    
    response5a = client.invoke(prompt5a, use_web=True)
    print(f"\n✅ Response:\n{response5a[:400]}..." if len(response5a) > 400 else f"\n✅ Response:\n{response5a}")
    
    # Query that doesn't need web search
    print("\n" + "-" * 40)
    prompt5b = "Explain the concept of recursion in programming."
    print(f"Prompt (with use_web=True): {prompt5b}")
    print("🔄 Model should answer without searching (general knowledge)...")
    
    response5b = client.invoke(prompt5b, use_web=True)
    print(f"\n✅ Response:\n{response5b[:400]}..." if len(response5b) > 400 else f"\n✅ Response:\n{response5b}")
    
    # Example 6: Multiple tools - model chooses the right one
    print("\n" + "=" * 60)
    print("🎯 Example 6: Multiple Tools Available")
    print("-" * 60)
    print("When multiple tools are available, the model chooses the best one.\n")
    
    prompt6 = "If I invest $10,000 at 7.5% annual interest, how much will I have after 5 years with compound interest?"
    print(f"Prompt: {prompt6}")
    print(f"Available tools: calculator, weather, web_search")
    print("\n🔄 Model should choose calculator (not web search)...")
    
    response6 = client.invoke_with_tools(
        prompt6,
        tools=all_tools,
        tool_functions=tool_functions
    )
    print(f"\n✅ Response:\n{response6}")
    
    # Cleanup
    client.close()
    print("\n" + "=" * 60)
    print("✅ Tool calling examples completed!")
    print("\n💡 Key Concepts Demonstrated:")
    print("   - Tools are defined as JSON schemas")
    print("   - The LLM decides WHEN to call tools (not always!)")
    print("   - Web search is only used for current/recent information")
    print("   - General knowledge questions are answered directly")
    print("   - use_web=True provides simple web search integration")


if __name__ == "__main__":
    main()
